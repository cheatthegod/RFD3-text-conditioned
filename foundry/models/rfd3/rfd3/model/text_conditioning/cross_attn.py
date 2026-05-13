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
        q_tokens : Tensor [B, L_p, c_s]
            Protein single-token features (the residual stream).
        kv_text : Tensor [B, L_t, c_text_hidden]
            Text hidden states already projected to c_text_hidden = c_s.
        text_mask : Tensor [B, L_t] bool, optional
            True where the text token is valid. If None, attend to all positions.
        """
        if kv_text is None:
            # No text -> identity (caller can avoid the call entirely).
            return q_tokens

        # Sanity check: per-row valid count == 0 means text was zeroed by CFG.
        # We still run the math (cheap) so all ranks stay in sync; gate*o_proj=0
        # at init keeps this safe.

        B, L_p, _ = q_tokens.shape
        L_t = kv_text.shape[1]

        h = self.norm_q(q_tokens)
        q = self.q_proj(h).view(B, L_p, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(kv_text)
            .view(B, L_t, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_text)
            .view(B, L_t, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_mask = None
        if text_mask is not None:
            # [B, L_t] -> [B, 1, 1, L_t]; SDPA expects True == "attend".
            attn_mask = text_mask.to(dtype=torch.bool)[:, None, None, :]
            # Edge-case: if a row has no valid tokens (CFG unconditional), fall
            # back to no-mask so SDPA does not nan-out. Our zero-init gate
            # ensures the result is still 0 at the residual.
            row_has_any = attn_mask.any(dim=-1, keepdim=True)
            attn_mask = torch.where(row_has_any, attn_mask, torch.ones_like(attn_mask))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        # [B, n_h, L_p, d_h] -> [B, L_p, c_s]
        out = out.transpose(1, 2).contiguous().view(B, L_p, self.c_s)
        out = self.o_proj(out)
        return q_tokens + self.gate * out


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
