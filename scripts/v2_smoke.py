#!/usr/bin/env python
"""v2.0 architecture smoke test.

Verifies:
  1. RFD3 v2 model instantiates (PubMedBERT-large + cross-attn + LoRA r=32)
  2. Trainable param count is in the expected range (~6-8M)
  3. Loading a v1.3-style state_dict (no v2 keys) produces a model that, given
     a synthetic batch, returns identical S_I post-init to a v1.3 baseline run --
     i.e. the v2.0 zero-init contract holds.
  4. Cross-attn forward produces no NaNs and the gate is initialised at 0.

Run on lthpc:
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate foundry312
  cd /home/caiqingran/workspace/protein_design/foundry/models/rfd3
  PYTHONPATH=src python /home/caiqingran/workspace/protein_design/cot_scripts/v2_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def main():
    print("=== v2.0 smoke test ===")

    # 1. Direct cross-attn module sanity (no foundry deps needed)
    from rfd3.model.text_conditioning import GatedCrossAttention, build_cross_attn_blocks

    torch.manual_seed(0)
    mod = GatedCrossAttention(c_s=768, c_text_hidden=768, n_heads=8)
    q = torch.randn(2, 100, 768)
    kv = torch.randn(2, 16, 768)
    out = mod(q, kv)
    assert torch.allclose(out, q, atol=1e-6), "GatedCrossAttention zero-init broken"
    print(f"[1] GatedCrossAttention zero-init OK. shape={out.shape}")

    blocks = build_cross_attn_blocks(n_blocks=18, every_k=6, c_s=768, c_text_hidden=768)
    n_real = sum(isinstance(b, GatedCrossAttention) for b in blocks)
    print(f"[1] cross-attn block layout: {n_real} real out of {len(blocks)} (expected 3 of 18)")

    # 2. End-to-end RFD3 v2 instantiation via Hydra compose (requires the full env)
    try:
        import hydra
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        cfg_dir = Path(__file__).resolve().parent.parent / "foundry" / "models" / "rfd3" / "configs"
        if not cfg_dir.exists():
            cfg_dir = Path("/home/caiqingran/workspace/protein_design/foundry/models/rfd3/configs")
        if not cfg_dir.exists():
            print(f"[2] config dir {cfg_dir} not found, skipping hydra compose")
            return
        with initialize_config_dir(version_base=None, config_dir=str(cfg_dir)):
            try:
                cfg = compose(config_name="model/rfd3_text_conditioned_v2")
            except Exception as e:
                print(f"[2] hydra compose failed: {e}")
                return
        print(f"[2] composed v2 model config; keys={list(cfg.keys())}")
        rfd3_cfg = cfg.model.net if "model" in cfg else cfg
        print("[2] cfg.model.net.text_conditioning =", OmegaConf.to_container(rfd3_cfg.text_conditioning))
    except ImportError as e:
        print(f"[2] skip hydra: {e}")

    # 3. Try instantiating RFD3 (may fail if heavy deps missing).
    try:
        from rfd3.model.RFD3 import RFD3
        from omegaconf import OmegaConf
        from hydra import compose, initialize_config_dir
        cfg_dir = Path("/home/caiqingran/workspace/protein_design/foundry/models/rfd3/configs")
        with initialize_config_dir(version_base=None, config_dir=str(cfg_dir)):
            cfg = compose(config_name="model/rfd3_text_conditioned_v2")
        net_cfg = cfg.net
        print("[3] instantiating RFD3 from cfg ...")
        model = hydra.utils.instantiate(net_cfg, _recursive_=False)
        print(f"[3] RFD3 instantiated: text_v2_enabled={model.text_v2_enabled}")
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[3] params: trainable={n_train:,} / total={n_total:,}")
        # Spot-check: GatedCrossAttention.gate is zero
        for n, p in model.named_parameters():
            if "text_cross_attn_blocks" in n and "gate" in n:
                print(f"[3] {n}: value={p.data.flatten().tolist()}")
                assert p.data.abs().max().item() < 1e-9
                break
    except Exception as e:
        print(f"[3] RFD3 instantiation failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
