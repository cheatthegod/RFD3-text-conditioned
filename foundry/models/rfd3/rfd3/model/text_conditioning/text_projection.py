"""Zero-initialised projection from text-pool to RFD3 token single dim.

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan.md §6.1 / §7.1):
- Both `weight` and `bias` are zero at init so that a pretrained RFD3 checkpoint
  loaded alongside this module is numerically identical to the unconditioned
  model on the first step. The regression test in
  `tests/test_text_conditioning_identity.py` enforces this invariant.
- Only ~0.3 M trainable parameters (= 768 * 384 + 384); this is the only new
  trainable component in v1.
"""

from __future__ import annotations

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

    Zero-init weight (no bias) so that loading a v1.3 checkpoint into a v2.0
    model produces the same output at step 0 (combined with the GatedCrossAttention
    o_proj zero-init and gate=0).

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
        nn.init.zeros_(self.proj.weight)
        self.c_text = int(c_text)
        self.c_s = int(c_s)

    def forward(self, text_hidden: torch.Tensor) -> torch.Tensor:
        """text_hidden: [B, L_t, c_text] -> [B, L_t, c_s]."""
        return self.proj(text_hidden)
