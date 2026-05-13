"""Zero-initialised projection from text-pool to RFD3 token single dim.

v2 fix (2026-05-10): TextHiddenProjection now uses Kaiming init + LayerNorm
to break the "double zero-init" deadlock with downstream GatedCrossAttention.
- Original: self.proj zero-init + cross-attn o_proj zero-init + gate=0 → all
  three pinned at 0 forever (no gradient path).
- Fix: Kaiming-init self.proj, add LayerNorm to stabilise K/V scale.
  Identity at init still holds because cross-attn gate=0 zeros the contribution.

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan.md §6.1 / §7.1):
- TextProjection (CLS path) keeps zero-init bias path: it adds to S_I directly,
  so a v1.3 ckpt + v2 module is identical at first step iff bias=0.
- TextHiddenProjection feeds cross-attn K/V, where gate=0 already gives identity.
  So we can use Kaiming + LayerNorm here without breaking ckpt compat.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TextProjection(nn.Module):
    """Linear(c_text, c_s) with zero-init weights and bias.

    Parameters
    ----------
    c_text : int
        Input dim (BiomedBERT-base = 768; PubMedBERT-large = 1024).
    c_s    : int
        Output dim; must match RFD3 token single dim `c_s` (default 384).
    """

    def __init__(self, c_text: int = 768, c_s: int = 384):
        super().__init__()
        self.proj = nn.Linear(c_text, c_s, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.c_text = int(c_text)
        self.c_s = int(c_s)

    def forward(self, text_pool: torch.Tensor) -> torch.Tensor:
        """text_pool: [B, c_text] -> bias: [B, c_s]."""
        return self.proj(text_pool)


class TextHiddenProjection(nn.Module):
    """v2.0: project full text last_hidden_state to c_s for cross-attention K/V.

    v2 fix: Kaiming init + LayerNorm to enable gradient flow into cross-attn.
    Identity-at-init for v1.3 ckpt is preserved because the downstream
    GatedCrossAttention has gate=0, which zeros the contribution regardless
    of what TextHiddenProjection outputs.

    Parameters
    ----------
    c_text : int
        Text encoder hidden_size (768 for BiomedBERT-base, 1024 for PubMedBERT-large).
    c_s : int
        Target dim, matching the protein single-token dim used as cross-attn K/V.
    """

    def __init__(self, c_text: int = 1024, c_s: int = 384):
        super().__init__()
        self.proj = nn.Linear(c_text, c_s, bias=False)
        # FIX (v2 refined): scaled Kaiming init (scale 0.1 — wider than o_proj
        # since this feeds cross-attn K/V which then go through softmax + LayerNorm).
        nn.init.kaiming_uniform_(self.proj.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.proj.weight.mul_(0.1)
        # FIX (v2): LayerNorm after projection to stabilise K/V scale (PubMedBERT
        # hidden states have non-uniform scale across batch / token).
        self.norm = nn.LayerNorm(c_s)
        self.c_text = int(c_text)
        self.c_s = int(c_s)

    def forward(self, text_hidden: torch.Tensor) -> torch.Tensor:
        """text_hidden: [B, L_t, c_text] -> [B, L_t, c_s]."""
        return self.norm(self.proj(text_hidden))
