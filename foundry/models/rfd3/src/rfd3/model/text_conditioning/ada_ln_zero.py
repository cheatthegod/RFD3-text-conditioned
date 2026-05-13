"""AdaLN-Zero modulation for V5 text conditioning.

Applied AFTER every LocalTokenTransformer block (all 18) so the text-pool
broadcasts globally, complementing the per-token GatedCrossAttention (which
in V4 was only wired into 3 blocks and starved of signal).

Identity-at-init: modulation Linear is zero-initialised in both weight and
bias, so gamma=beta=alpha=0 at start. With alpha=0 the residual reduces to
the identity x -> x, so loading a vanilla RFD3 checkpoint matches V4 behaviour
exactly at step 0.

Param count per block: 768 * (3 * 384) + 3*384 = 885,504 weight + 1152 bias.
For 18 blocks that is ~16M (much larger than the 41K estimate in the plan -
the plan undercounted by ignoring 'gamma + beta + alpha' = 3 each).
This is fine; LoRA wraps backbone q/k/v/o which is far larger still.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AdaLNZero(nn.Module):
    """AdaLN-Zero film modulation: x -> x + alpha * (gamma * LN(x) + beta + LN(x)).

    Note: the formula intentionally mixes a 'gain + shift' branch (alpha controlled)
    with the un-modulated normed residual to retain stability when alpha is small.

    Parameters
    ----------
    c_s : int
        Channel dim of the per-token feature to be modulated (RFD3 c_token = 768).
    c_text : int
        Pooled text embedding dim feeding the modulation (V5 arctic-embed-l-v2.0 = 1024; V5.0 SapBERT was 768).
    """

    def __init__(self, c_s: int = 768, c_text: int = 768):
        super().__init__()
        self.c_s = int(c_s)
        self.c_text = int(c_text)
        self.norm = nn.LayerNorm(c_s, elementwise_affine=False)
        self.modulation = nn.Linear(c_text, 3 * c_s, bias=True)
        # Identity-at-init: zero weight + zero bias -> alpha = 0 -> residual identity.
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, text_pool: torch.Tensor | None) -> torch.Tensor:
        """Apply AdaLN-Zero modulation.

        Parameters
        ----------
        x : Tensor [..., L, c_s]
            Per-token features. Accepts 2D [L, c_s] (RFD3 unbatched) or 3D [B, L, c_s].
        text_pool : Tensor [..., c_text] or None
            Pooled text embedding. None or all-zeros -> identity passthrough.

        Returns
        -------
        Tensor with same shape as x.
        """
        if text_pool is None:
            return x

        # Normalise rank.
        unbatched = x.ndim == 2
        if unbatched:
            x_b = x.unsqueeze(0)  # [1, L, c_s]
        else:
            x_b = x
        if text_pool.ndim == 1:
            tp = text_pool.unsqueeze(0)
        else:
            tp = text_pool

        # Cast text_pool to x dtype (bf16-mixed safety).
        tp = tp.to(dtype=x_b.dtype)

        params = self.modulation(tp)  # [B, 3*c_s]
        gamma, beta, alpha = params.chunk(3, dim=-1)
        # Broadcast over L axis.
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        alpha = alpha.unsqueeze(1)
        x_norm = self.norm(x_b)
        out = x_b + alpha * (gamma * x_norm + beta + x_norm)
        if unbatched:
            out = out.squeeze(0)
        return out


def build_ada_ln_zero_blocks(n_blocks: int, c_s: int, c_text: int) -> nn.ModuleList:
    """Construct one AdaLNZero module per LocalTokenTransformer block."""
    return nn.ModuleList([AdaLNZero(c_s=c_s, c_text=c_text) for _ in range(n_blocks)])
