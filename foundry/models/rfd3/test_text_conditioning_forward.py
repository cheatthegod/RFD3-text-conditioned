"""Phase 5 — Minimal forward-path regression for Path A text conditioning.

Verifies that:
  1. `RFD3._maybe_encode_text` correctly runs BiomedBERT on input["function_text"]
     and populates input["f"]["text_pool"] (shape [B, 768], fp32).
  2. When function_text is absent and text_pool is absent, no mutation happens.
  3. The zero-init TextProjection inside TokenInitializer preserves S_I
     (bit-exact: S_I_without_text == S_I_with_text, modulo the token_initializer's
     internal S_I updates that occur before text_pool is added).

This stops short of a full RFD3 forward (which needs a valid `f` dict with many
protein features) -- that is left for the hydra-driven training smoke.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hydra
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def build_model():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
        cfg = compose(config_name="model/rfd3_text_conditioned")
    return hydra.utils.instantiate(cfg.model.net, _recursive_=False)


def test_maybe_encode_populates_text_pool():
    model = build_model()
    model.cuda()
    # Minimal f with just restype so _maybe_encode_text can read device.
    input = {
        "f": {"restype": torch.zeros(8, dtype=torch.long, device="cuda")},
        "function_text": ["A hydrolase that cleaves peptide bonds."],
    }
    assert "text_pool" not in input["f"]
    model._maybe_encode_text(input)
    assert "text_pool" in input["f"]
    pool = input["f"]["text_pool"]
    assert pool.shape == (1, 768), pool.shape
    assert pool.dtype == torch.float32, pool.dtype
    assert pool.device.type == "cuda"
    # BiomedBERT output for a non-empty prompt should not be all zeros.
    assert pool.abs().sum().item() > 0
    print(f"[test_maybe_encode_populates_text_pool] OK  pool|.|={pool.abs().sum().item():.1f}")


def test_no_function_text_no_mutation():
    model = build_model()
    model.cuda()
    input = {
        "f": {"restype": torch.zeros(8, dtype=torch.long, device="cuda")},
    }
    model._maybe_encode_text(input)
    assert "text_pool" not in input["f"]
    print("[test_no_function_text_no_mutation] OK")


def test_precached_pool_is_respected():
    """If caller provides text_pool, encoder must not overwrite it."""
    model = build_model()
    model.cuda()
    cached = torch.randn(1, 768, device="cuda")
    input = {
        "f": {
            "restype": torch.zeros(8, dtype=torch.long, device="cuda"),
            "text_pool": cached.clone(),
        },
        "function_text": ["some different text that would encode differently"],
    }
    model._maybe_encode_text(input)
    # Pool must not be overwritten (caller's precomputed pool is trusted).
    assert torch.equal(input["f"]["text_pool"], cached)
    print("[test_precached_pool_is_respected] OK")


def test_text_projection_zero_under_various_inputs():
    """TextProjection inside TokenInitializer must output exact 0 at init."""
    model = build_model()
    model.cuda()
    proj = model.token_initializer.text_projection
    for bsz in [1, 4, 16]:
        pool = torch.randn(bsz, 768, device="cuda")
        bias = proj(pool)
        assert torch.all(bias == 0), (
            f"zero-init projection should output 0; got max|bias|={bias.abs().max()}"
        )
    print("[test_text_projection_zero_under_various_inputs] OK")


def test_cfg_features_contains_text_pool():
    model = build_model()
    assert "text_pool" in model.cfg_features, model.cfg_features
    print(f"[test_cfg_features_contains_text_pool] OK  cfg_features={model.cfg_features}")


def main():
    for t in [
        test_maybe_encode_populates_text_pool,
        test_no_function_text_no_mutation,
        test_precached_pool_is_respected,
        test_text_projection_zero_under_various_inputs,
        test_cfg_features_contains_text_pool,
    ]:
        t()
    print("\nALL FORWARD-PATH REGRESSION TESTS PASSED")


if __name__ == "__main__":
    main()
