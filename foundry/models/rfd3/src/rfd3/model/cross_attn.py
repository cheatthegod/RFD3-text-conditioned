"""Gated cross-attention from protein tokens to text token hidden states.

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan_v2.md §2.3):
- Q is protein single-token features S_I (shape [B, L_p, c_s]).
- K, V are produced from text encoder hidden states (already projected to c_s
  by `TextHiddenProjection`, shape [B, L_t, c_s]).
- The output projection is zero-initialised AND gated by a single learnable
  scalar `gate` initialised at 0.  Both must be zero for the v1.3 -> v2.0
  identity property to hold (loading a v1.3 checkpoint into a v2.0 model with
  cross-attn modules yields bit-exact baseline output until training updates
  these weights).
- text_mask is a boolean tensor with True where the text token is valid.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttention(nn.Module):
    """Multi-head cross-attention with zero-init output and learnable gate.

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
        # Zero-init output -> module output is zero at init.
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.o_proj.bias)
        # Learnable scalar gate, zero-init -> additional safety, the Q residual is
        # untouched at init even if optimisation accidentally moves o_proj.
        self.gate = nn.Parameter(torch.zeros(1))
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
                )
            )
        else:
            mods.append(nn.Identity())
    return nn.ModuleList(mods)
