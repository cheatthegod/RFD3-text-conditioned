"""Lightweight LoRA for RFD3 Path A v1.2.

Design goals (see RFD3_Text_Conditioned_FineTuning_Plan.md §6 v1.2 revision):
- Only wrap `nn.Linear` modules whose final name matches a configured whitelist.
- Base weights stay frozen; only A and B are trainable.
- B is zero-initialised so the wrapped module behaves identically to the base
  Linear at step 0 (preserves the pretrained RFD3 behaviour until training).
- No PEFT dependency (keeps checkpoint / EMA layout stable, and lets us
  hand-place LoRA exactly where we want).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA wrapper: y = base(x) + (alpha / r) * B(A(x))."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scale = self.alpha / max(self.r, 1)
        self.in_features = base.in_features
        self.out_features = base.out_features

        # Freeze base weights.
        for p in self.base.parameters():
            p.requires_grad = False

        # LoRA adapters (bias-free, as is standard).
        self.lora_A = nn.Linear(self.in_features, self.r, bias=False)
        self.lora_B = nn.Linear(self.r, self.out_features, bias=False)
        # Kaiming init for A, zero init for B -> output delta == 0 at step 0.
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(self.dropout(x)))
        # RFD3 uses `MultiDimLinear(nn.Linear)` subclasses whose forward reshapes
        # the output to [..., *out_shape] (e.g. [..., n_head, head_dim]). Our
        # lora_B produces a flat [..., out_features] tensor, so we need to mirror
        # the base layer's reshape before the additive combine.
        out_shape = getattr(self.base, "out_shape", None)
        if out_shape is not None:
            delta = delta.reshape(x.shape[:-1] + tuple(out_shape))
        return base_out + self.scale * delta

    def merge(self) -> nn.Linear:
        """Return a plain nn.Linear with LoRA merged into the weights.

        Useful for final deployment / saving a merged checkpoint. Note that if
        the wrapped base is a MultiDimLinear (with a reshape in its forward),
        the caller is responsible for preserving that reshape wrapper; this
        helper only returns the updated weight matrix.
        """
        merged = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            delta_w = self.scale * (self.lora_B.weight @ self.lora_A.weight)
            merged.weight.copy_(self.base.weight + delta_w)
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def _matches(full_name: str, target_suffixes: Iterable[str]) -> bool:
    """Return True iff the last segment of `full_name` is in `target_suffixes`."""
    last = full_name.rsplit(".", 1)[-1]
    return last in target_suffixes


def _excluded(full_name: str, exclude_prefixes: Iterable[str]) -> bool:
    return any(full_name.startswith(p) for p in exclude_prefixes)


def apply_lora(
    model: nn.Module,
    target_suffixes: Iterable[str] = ("to_q", "to_k", "to_v", "to_o"),
    r: int = 16,
    alpha: float | None = None,
    dropout: float = 0.0,
    exclude_prefixes: Iterable[str] = ("text_encoder",),
) -> int:
    """Replace every nn.Linear whose final-segment name matches `target_suffixes`
    with a LoRALinear wrapper, in-place. Returns the number of replacements.

    Excludes any module whose full dotted name starts with a prefix in
    `exclude_prefixes` (default excludes the frozen BiomedBERT encoder so we
    never accidentally touch its attention linears).
    """
    target_set = set(target_suffixes)
    exclude_list = tuple(exclude_prefixes)
    # First pass: collect replacements to perform. (Don't mutate during iteration.)
    to_replace: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if _excluded(full_name, exclude_list):
            continue
        if not _matches(full_name, target_set):
            continue
        # Find parent module + attribute name.
        parent_name, _, attr = full_name.rpartition(".")
        parent = model if parent_name == "" else model.get_submodule(parent_name)
        to_replace.append((parent, attr, module))

    for parent, attr, linear in to_replace:
        setattr(parent, attr, LoRALinear(linear, r=r, alpha=alpha, dropout=dropout))
    return len(to_replace)


def freeze_all_but_lora_and_modules(
    model: nn.Module,
    trainable_prefixes: Iterable[str] = (),
) -> tuple[int, int]:
    """Set requires_grad=True only on LoRA adapters (lora_A/lora_B) and any
    module whose dotted name starts with one of the `trainable_prefixes`.

    All other parameters are frozen.

    Returns (n_trainable_params, n_total_params).
    """
    trainable_prefixes = tuple(trainable_prefixes)
    n_trainable = 0
    n_total = 0
    for name, p in model.named_parameters():
        n_total += p.numel()
        is_lora = ("lora_A" in name) or ("lora_B" in name)
        is_explicit_trainable = any(name.startswith(prefix) for prefix in trainable_prefixes)
        if is_lora or is_explicit_trainable:
            p.requires_grad = True
            n_trainable += p.numel()
        else:
            p.requires_grad = False
    return n_trainable, n_total
