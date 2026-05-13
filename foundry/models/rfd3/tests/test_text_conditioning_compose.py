"""Hydra compose + model instantiation smoke test (Path A v1).

What this checks
----------------
1. `configs/model/rfd3_text_conditioned.yaml` composes under Hydra without
   missing-defaults / typo errors.
2. `RFD3(**cfg.model.net)` instantiates end-to-end. This exercises:
   - FrozenBiomedBERT download / load (requires internet the first time).
   - TextProjection zero-init.
   - TokenInitializer accepts the `text_projection` kwarg we added.
   - `cfg_features` correctly extends to include "text_pool".
3. A forward pass is NOT attempted -- we rely on unit tests for the
   injection arithmetic and Phase 5 sanity for end-to-end behaviour.

Run (from the rfd3 package root):
    FOUNDRY_CKPT=/dev/null /home/ubuntu/miniconda3/envs/foundry312/bin/python \
        tests/test_text_conditioning_compose.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hydra
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def main():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
        cfg = compose(config_name="model/rfd3_text_conditioned", overrides=[])

    # Sanity: text_conditioning was composed in.
    assert "text_conditioning" in cfg.model.net, (
        f"expected net.text_conditioning in composed config, got keys: {list(cfg.model.net.keys())}"
    )
    tc = cfg.model.net.text_conditioning
    assert tc.encoder._target_.endswith("FrozenBiomedBERT")
    assert tc.projection._target_.endswith("TextProjection")
    print("[compose] OK -- text_conditioning present under net.text_conditioning")

    # Instantiate the RFD3 net (downloads BiomedBERT the first time ~450MB).
    # RFD3.__init__ performs manual instantiation of diffusion_module (needing
    # c_atom/c_s/etc. kwargs) and text_conditioning; we therefore use
    # _recursive_=False so sub-configs arrive as DictConfigs.
    print("[instantiate] building RFD3 + FrozenBiomedBERT + TextProjection ...")
    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False)
    print(f"[instantiate] OK -- model class: {type(model).__name__}")

    # Invariants we rely on downstream.
    assert model.text_encoder is not None, "text_encoder should be built"
    assert model.text_encoder.hidden_dim == 768
    assert "text_pool" in model.cfg_features, (
        f"cfg_features should include 'text_pool'; got {model.cfg_features}"
    )
    print(f"[invariants] cfg_features = {model.cfg_features}")

    # TextProjection zero-init lives inside TokenInitializer.
    proj = model.token_initializer.text_projection
    assert proj is not None, "TokenInitializer.text_projection must be set"
    import torch

    assert torch.all(proj.proj.weight == 0), "projection weight must be zero at init"
    assert torch.all(proj.proj.bias == 0), "projection bias must be zero at init"
    print("[invariants] TextProjection is zero-initialised")

    # Parameter count: text_conditioning adds ~0.3M trainable params.
    new_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.requires_grad and "text_conditioning" in n
    )
    proj_params = sum(
        p.numel() for p in model.token_initializer.text_projection.parameters()
    )
    # FrozenBiomedBERT is instantiated but its params should not require grad.
    bert_params = sum(
        p.numel()
        for p in model.text_encoder.encoder.parameters()
        if p.requires_grad
    )
    print(f"[params] text_projection trainable = {proj_params:_}")
    print(f"[params] BiomedBERT trainable      = {bert_params:_}  (expect 0)")
    assert bert_params == 0, "BiomedBERT must be frozen"
    assert 100_000 < proj_params < 500_000, (
        f"expected ~295_296 projection params, got {proj_params}"
    )
    print("\nALL COMPOSE + INSTANTIATE TESTS PASSED")


if __name__ == "__main__":
    main()
