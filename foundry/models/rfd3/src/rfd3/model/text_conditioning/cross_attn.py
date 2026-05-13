"""Gated cross-attention from protein tokens to text token hidden states.

v2 fix (2026-05-10): break "double zero-init dead module" pathology.
- Original: gate=0 AND o_proj=0 → both stuck at 0 forever (no gradient flows).
- v3 sanity check on epoch-571 confirmed: gate=0.000, o_proj norm=0.000 after 1 epoch.
- Fix: keep gate=0 (preserves identity-at-init for v1.3 ckpt loading) but
  initialize o_proj with Kaiming so that gate receives gradient through it.

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan_v2.md §2.3):
- Q is protein single-token features S_I (shape [B, L_p, c_s]).
- K, V are produced from text encoder hidden states (already projected to c_s
  by `TextHiddenProjection`, shape [B, L_t, c_s]).
- Output = q + gate * o_proj(attn(...)).
- Identity-at-init: gate=0 → output=q regardless of o_proj. ✓
- Gradient flow: ∂L/∂gate = ∂L/∂out · o_proj_output. With o_proj=Kaiming,
  o_proj_output is nonzero → gate gets nonzero gradient → can grow → o_proj
  gets gradient through gate · ... once gate > 0.
- text_mask is a boolean tensor with True where the text token is valid.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttention(nn.Module):
    """Multi-head cross-attention with Kaiming-init output and zero-init gate.

    Parameters
    ----------
    c_s : int
        Protein single-token dim (and the projected text hidden dim).
    c_text_hidden : int
        Input dim for K/V (set to c_s when text hidden is pre-projected).
    n_heads : int
        Number of attention heads. Must divide c_s.
    dropout : float
        Dropout applied inside the attention.
    """

    def __init__(
        self,
        c_s: int = 384,
        c_text_hidden: int = 384,
        n_heads: int = 8,
        dropout: float = 0.0,
        init_gate: float = 0.0,
    ):
        super().__init__()
        if c_s % n_heads != 0:
            raise ValueError(f"c_s={c_s} not divisible by n_heads={n_heads}")
        self.c_s = int(c_s)
        self.n_heads = int(n_heads)
        self.head_dim = self.c_s // self.n_heads
        self.norm_q = nn.LayerNorm(c_s)
        self.q_proj = nn.Linear(c_s, c_s, bias=False)
        self.k_proj = nn.Linear(c_text_hidden, c_s, bias=False)
        self.v_proj = nn.Linear(c_text_hidden, c_s, bias=False)
        self.o_proj = nn.Linear(c_s, c_s, bias=True)
        # FIX (v2 refined): small-scale Kaiming init for o_proj (scale=0.01).
        # Combined with gate=0, identity at init still holds (gate * o_proj_out = 0),
        # but gate now receives gradient through o_proj_out (NOT zero).
        # Scale 0.01 (vs full Kaiming) prevents large initial perturbation when
        # gate first moves away from 0.
        nn.init.kaiming_uniform_(self.o_proj.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.o_proj.weight.mul_(0.01)
        nn.init.zeros_(self.o_proj.bias)
        # Learnable scalar gate. v5 default 0.0 preserved for v4 ckpt compat;
        # v5 config sets init_gate=0.1 so signal flows even early in training
        # (gate=0 in v4 was too small + lost in sampler noise per CFG sweep).
        self.gate = nn.Parameter(torch.full((1,), float(init_gate)))
        self.attn_dropout_p = float(dropout)

    def forward(
        self,
        q_tokens: torch.Tensor,
        kv_text: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply gated cross-attention, return q_tokens + gate * out.

        Parameters
        ----------
        q_tokens : Tensor [..., L_p, c_s]
            Protein single-token features. Accepts unbatched [L_p, c_s] (RFD3
            single-example mode) or batched [B, L_p, c_s].
        kv_text : Tensor [..., L_t, c_text_hidden]
            Text hidden states projected to c_text_hidden. Shape rank should match
            q_tokens (2D vs 3D). If 3D and q_tokens is 2D, the leading batch dim is
            squeezed.
        text_mask : Tensor [..., L_t] bool, optional
            True where the text token is valid. Rank should match q_tokens.
        """
        if kv_text is None:
            return q_tokens

        # Normalise rank. RFD3 runs single-example so q_tokens is usually 2D.
        unbatched = q_tokens.ndim == 2
        if unbatched:
            q_tokens_b = q_tokens.unsqueeze(0)
        else:
            q_tokens_b = q_tokens
        if kv_text.ndim == 2:
            kv_text_b = kv_text.unsqueeze(0)
        else:
            kv_text_b = kv_text
            if unbatched and kv_text_b.shape[0] == 1:
                # Caller may have left a batch dim on text -> match q_tokens later
                pass
        if text_mask is not None and text_mask.ndim == 1:
            text_mask = text_mask.unsqueeze(0)

        B, L_p, _ = q_tokens_b.shape
        L_t = kv_text_b.shape[1]
        # Broadcast batch if needed so q and kv have matching B dim.
        if kv_text_b.shape[0] != B:
            if kv_text_b.shape[0] == 1:
                kv_text_b = kv_text_b.expand(B, -1, -1)
            else:
                # Fallback: use first row for all
                kv_text_b = kv_text_b[:1].expand(B, -1, -1)
        if text_mask is not None and text_mask.shape[0] != B:
            if text_mask.shape[0] == 1:
                text_mask = text_mask.expand(B, -1)
            else:
                text_mask = text_mask[:1].expand(B, -1)

        h = self.norm_q(q_tokens_b)
        q = self.q_proj(h).view(B, L_p, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(kv_text_b)
            .view(B, L_t, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_text_b)
            .view(B, L_t, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_mask = None
        if text_mask is not None:
            attn_mask = text_mask.to(dtype=torch.bool)[:, None, None, :]
            row_has_any = attn_mask.any(dim=-1, keepdim=True)
            attn_mask = torch.where(row_has_any, attn_mask, torch.ones_like(attn_mask))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, L_p, self.c_s)
        out = self.o_proj(out)
        result = q_tokens_b + self.gate * out
        if unbatched:
            result = result.squeeze(0)
        return result


def build_cross_attn_blocks(
    n_blocks: int,
    every_k: int,
    c_s: int,
    c_text_hidden: int,
    n_heads: int = 8,
    dropout: float = 0.0,
    init_gate: float = 0.0,
) -> nn.ModuleList:
    """Build a parallel ModuleList aligned with LocalTokenTransformer.blocks.

    Returns a ModuleList of length n_blocks, where positions whose index satisfies
    `(i+1) % every_k == 0` host a real GatedCrossAttention and the rest are
    `nn.Identity()` placeholders.  This way LocalTokenTransformer.forward can
    iterate `zip(self.blocks, self.text_cross_attn_blocks)` with a uniform call.
    """
    if every_k <= 0:
        raise ValueError(f"every_k must be positive, got {every_k}")
    mods: list[nn.Module] = []
    for i in range(n_blocks):
        if (i + 1) % every_k == 0:
            mods.append(
                GatedCrossAttention(
                    c_s=c_s,
                    c_text_hidden=c_text_hidden,
                    n_heads=n_heads,
                    dropout=dropout,
                    init_gate=init_gate,
                )
            )
        else:
            mods.append(nn.Identity())
    return nn.ModuleList(mods)
