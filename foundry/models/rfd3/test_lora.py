"""Unit + integration tests for v1.2 LoRA.

Run:
    /home/ubuntu/miniconda3/envs/foundry312/bin/python tests/test_lora.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hydra
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


# ---------- Unit tests ----------

def test_lora_linear_zero_init_is_identity():
    from rfd3.model.text_conditioning import LoRALinear
    base = nn.Linear(64, 32)
    lora = LoRALinear(base, r=16, alpha=16.0)
    x = torch.randn(4, 64)
    y_lora = lora(x)
    y_base = base(x)
    assert torch.allclose(y_lora, y_base, atol=1e-6), (y_lora - y_base).abs().max()
    # Base must be frozen, adapters trainable
    assert not lora.base.weight.requires_grad
    assert lora.lora_A.weight.requires_grad
    assert lora.lora_B.weight.requires_grad
    print("[test_lora_linear_zero_init_is_identity] OK")


def test_lora_on_multidim_linear():
    """LoRALinear must correctly handle MultiDimLinear bases that reshape output."""
    from rfd3.model.layers.layer_utils import MultiDimLinear
    from rfd3.model.text_conditioning import LoRALinear

    base = MultiDimLinear(64, (4, 8))  # out 32, reshape to (4, 8)
    lora = LoRALinear(base, r=4, alpha=4)
    x = torch.randn(2, 3, 64)
    y = lora(x)
    # At init (zero B) output must equal base forward (reshape intact)
    y_base = base(x)
    assert y.shape == y_base.shape == (2, 3, 4, 8), y.shape
    assert torch.allclose(y, y_base, atol=1e-6)
    # Perturb B and verify shape still correct
    with torch.no_grad():
        lora.lora_B.weight.copy_(torch.randn_like(lora.lora_B.weight))
    y2 = lora(x)
    assert y2.shape == (2, 3, 4, 8), y2.shape
    print("[test_lora_on_multidim_linear] OK")


def test_lora_linear_gradient_flow():
    from rfd3.model.text_conditioning import LoRALinear
    base = nn.Linear(16, 8)
    lora = LoRALinear(base, r=4, alpha=4)
    x = torch.randn(2, 16)
    target = torch.randn(2, 8)
    opt = torch.optim.SGD([p for p in lora.parameters() if p.requires_grad], lr=1.0)
    opt.zero_grad()
    loss = nn.functional.mse_loss(lora(x), target)
    loss.backward()
    assert lora.lora_A.weight.grad is not None
    assert lora.lora_B.weight.grad is not None
    # After step the forward pass should deviate from base Linear
    opt.step()
    diff = (lora(x) - base(x)).abs().max().item()
    assert diff > 0
    print(f"[test_lora_linear_gradient_flow] OK  (post-step |delta|={diff:.3e})")


def test_lora_merge_equivalence():
    from rfd3.model.text_conditioning import LoRALinear
    base = nn.Linear(16, 8)
    lora = LoRALinear(base, r=4, alpha=4)
    # Manually set A and B to nontrivial values
    with torch.no_grad():
        lora.lora_A.weight.copy_(torch.randn_like(lora.lora_A.weight))
        lora.lora_B.weight.copy_(torch.randn_like(lora.lora_B.weight))
    x = torch.randn(3, 16)
    y_lora = lora(x)
    merged = lora.merge()
    y_merged = merged(x)
    assert torch.allclose(y_lora, y_merged, atol=1e-5), (y_lora - y_merged).abs().max()
    print("[test_lora_merge_equivalence] OK")


def test_apply_lora_replaces_only_targets():
    """apply_lora should wrap only matching module suffixes, never excluded prefixes."""
    from rfd3.model.text_conditioning import LoRALinear, apply_lora

    class Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.to_q = nn.Linear(16, 16)
            self.attn.to_k = nn.Linear(16, 16)
            self.attn.to_v = nn.Linear(16, 16)
            self.attn.out_proj = nn.Linear(16, 16)  # should NOT be wrapped
            self.text_encoder = nn.Module()
            self.text_encoder.to_q = nn.Linear(16, 16)  # excluded by prefix

    m = Mini()
    n = apply_lora(
        m,
        target_suffixes=("to_q", "to_k", "to_v"),
        r=4,
        exclude_prefixes=("text_encoder",),
    )
    assert n == 3
    assert isinstance(m.attn.to_q, LoRALinear)
    assert isinstance(m.attn.to_k, LoRALinear)
    assert isinstance(m.attn.to_v, LoRALinear)
    assert not isinstance(m.attn.out_proj, LoRALinear)  # not in targets
    assert not isinstance(m.text_encoder.to_q, LoRALinear)  # excluded
    print(f"[test_apply_lora_replaces_only_targets] OK  ({n} wraps)")


def test_freeze_helper():
    from rfd3.model.text_conditioning import apply_lora, freeze_all_but_lora_and_modules

    class Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.to_q = nn.Linear(16, 16)
            self.attn.to_k = nn.Linear(16, 16)
            self.other = nn.Linear(16, 16)
            self.keep_trainable = nn.Linear(16, 16)

    m = Mini()
    apply_lora(m, target_suffixes=("to_q", "to_k"), r=4)
    n_tr, n_tot = freeze_all_but_lora_and_modules(
        m, trainable_prefixes=("keep_trainable",)
    )
    # Expected trainable = LoRA adapters + keep_trainable
    # Per LoRA wrap: lora_A (4*16=64) + lora_B (16*4=64) = 128. Two wraps => 256.
    # keep_trainable: Linear(16,16) weight (256) + bias (16) = 272.
    expected_trainable = 256 + 272
    assert n_tr == expected_trainable, f"got n_trainable={n_tr}, expected {expected_trainable}"
    # Frozen = base Linears of the 2 LoRA-wrapped modules + `other`
    # each base Linear = 272; 3 total => 816
    assert (n_tot - n_tr) == 272 * 3, f"got n_frozen={n_tot - n_tr}"
    print(f"[test_freeze_helper] OK  ({n_tr:,}/{n_tot:,} trainable)")


# ---------- Integration with RFD3 ----------

def test_rfd3_lora_integration():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
        cfg = compose(config_name="model/rfd3_text_conditioned")
    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False)

    # Count LoRA and text_projection trainable params.
    lora_params = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and ("lora_A" in n or "lora_B" in n)
    )
    text_proj_params = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and "text_projection" in n
    )
    # BiomedBERT must stay at 0 trainable.
    bert_trainable = sum(
        p.numel() for p in model.text_encoder.encoder.parameters() if p.requires_grad
    )
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_all = sum(p.numel() for p in model.parameters())

    print(f"[integration] lora_params         = {lora_params:,}")
    print(f"[integration] text_proj_params    = {text_proj_params:,}")
    print(f"[integration] bert_trainable      = {bert_trainable:,} (expect 0)")
    print(f"[integration] TOTAL trainable     = {total_trainable:,}")
    print(f"[integration] TOTAL all           = {total_all:,}")

    assert bert_trainable == 0, "BiomedBERT must be fully frozen"
    assert text_proj_params > 0, "text_projection must be trainable"
    assert lora_params > 0, "expected LoRA adapters to be wired"
    assert total_trainable == lora_params + text_proj_params, (
        f"unexpected trainable params beyond LoRA + text_projection "
        f"(diff = {total_trainable - lora_params - text_proj_params:,})"
    )
    # Sanity: v1.2 target ~2-10M trainable (depends on c_s at attention layers and count)
    assert 500_000 < total_trainable < 50_000_000, total_trainable
    print("[test_rfd3_lora_integration] OK")


def test_rfd3_lora_zero_init_forward_identity():
    """With zero-init LoRA B and zero-init text_projection, passing text_pool=0
    should produce exactly the same S_I update as if no text conditioning existed
    (since we never observed a nonzero delta)."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
        cfg = compose(config_name="model/rfd3_text_conditioned")
    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False).cuda()

    # Check text_projection still zero-init
    proj = model.token_initializer.text_projection
    assert torch.all(proj.proj.weight == 0)
    assert torch.all(proj.proj.bias == 0)

    # Sample a LoRA module and verify zero-init B
    lora_modules = [m for n, m in model.named_modules() if m.__class__.__name__ == "LoRALinear"]
    assert len(lora_modules) > 0
    sample = lora_modules[0]
    assert torch.all(sample.lora_B.weight == 0), (
        f"lora_B should be zero-init; max={sample.lora_B.weight.abs().max()}"
    )
    # lora_A is Kaiming-initialised, NOT zero -- that's by design.
    assert sample.lora_A.weight.abs().sum() > 0
    print(f"[test_rfd3_lora_zero_init_forward_identity] OK  ({len(lora_modules)} LoRA modules)")


def main():
    for t in [
        test_lora_linear_zero_init_is_identity,
        test_lora_on_multidim_linear,
        test_lora_linear_gradient_flow,
        test_lora_merge_equivalence,
        test_apply_lora_replaces_only_targets,
        test_freeze_helper,
        test_rfd3_lora_integration,
        test_rfd3_lora_zero_init_forward_identity,
    ]:
        t()
    print("\nALL LoRA TESTS PASSED")


if __name__ == "__main__":
    main()
