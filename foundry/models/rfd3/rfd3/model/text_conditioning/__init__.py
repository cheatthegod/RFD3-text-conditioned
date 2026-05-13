"""Text conditioning modules for RFD3 Path A (v1.3 LoRA + v2.0 cross-attn)."""

from .cross_attn import GatedCrossAttention, build_cross_attn_blocks
from .lora import (
    LoRALinear,
    apply_lora,
    freeze_all_but_lora_and_modules,
)
from .text_encoder import FrozenBiomedBERT
from .text_projection import TextHiddenProjection, TextProjection

__all__ = [
    "FrozenBiomedBERT",
    "TextProjection",
    "TextHiddenProjection",
    "GatedCrossAttention",
    "build_cross_attn_blocks",
    "LoRALinear",
    "apply_lora",
    "freeze_all_but_lora_and_modules",
]
