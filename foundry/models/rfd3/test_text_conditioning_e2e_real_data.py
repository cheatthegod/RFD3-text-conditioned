"""Phase 5 — End-to-end smoke using REAL Prot2Text enzyme data + cached pool.

Validates the production text-conditioning path:
  1. Read a real row from train_enzyme.csv -> (example_id, function_text).
  2. Load the row-aligned cached text_pool vector from text_pool_train_enzyme.npy.
  3. Construct a minimal input dict mirroring what the dataset wrapper + trainer
     assemble at training time.
  4. Feed through RFD3._maybe_encode_text. Since text_pool is pre-cached, the
     encoder must be a no-op (precache takes precedence).
  5. Feed the same input but WITHOUT the cached pool, and assert the encoder
     produces a vector of the correct shape/dtype/device.

Run:
    /home/ubuntu/miniconda3/envs/foundry312/bin/python \
        tests/test_text_conditioning_e2e_real_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import hydra
import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
DATA_ROOT = Path(
    "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Text-Data"
)
CSV_PATH = DATA_ROOT / "rfd3_monomer_64_1024/train_enzyme.csv"
POOL_PATH = DATA_ROOT / "rfd3_monomer_64_1024/text_pool_train_enzyme.npy"


def build_model():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
        cfg = compose(config_name="model/rfd3_text_conditioned")
    return hydra.utils.instantiate(cfg.model.net, _recursive_=False)


def test_real_enzyme_row_with_precached_pool():
    print("[setup] loading train_enzyme.csv + text_pool ...")
    df = pd.read_csv(CSV_PATH, nrows=5)
    pool = np.load(POOL_PATH, mmap_mode="r")
    assert pool.shape[0] >= 5
    print(f"[setup] csv rows={len(df)}  pool shape={pool.shape}  dtype={pool.dtype}")

    print("[setup] building RFD3 (first call downloads BiomedBERT) ...")
    model = build_model().cuda()

    for i in range(3):
        row = df.iloc[i]
        text = str(row["function_text"])
        cached_vec = torch.from_numpy(pool[i].astype(np.float32)).cuda()
        input = {
            "f": {
                "restype": torch.zeros(int(row["sequence_length"]), dtype=torch.long, device="cuda"),
                "text_pool": cached_vec.clone(),
            },
            "function_text": [text],
        }
        # Precache path: _maybe_encode_text must NOT overwrite the cached vector.
        model._maybe_encode_text(input)
        assert torch.equal(input["f"]["text_pool"], cached_vec), (
            f"pre-cached pool was overwritten for row {i} ({row['accession']})"
        )
        print(
            f"[row {i}] acc={row['accession']}  len={row['sequence_length']}  "
            f"text[:60]={text[:60]!r}  pool|.|={cached_vec.abs().sum().item():.1f}  "
            f"precache respected=True"
        )

    print("\n[e2e] precache fast path verified on 3 real enzyme rows")


def test_real_enzyme_row_online_encoding():
    """With no cached pool, online encoding must yield the SAME vector
    (up to numerical precision) as the one saved in our npy cache."""
    print("\n[setup] online encoding verification against cache ...")
    df = pd.read_csv(CSV_PATH, nrows=3)
    pool = np.load(POOL_PATH, mmap_mode="r")
    model = build_model().cuda()
    # The cached pool was computed with dtype fp16. Online encoder runs fp16.
    # We compare with a relatively loose rtol because of fp16 <-> fp32 round trips
    # that happen inside BiomedBERT.
    max_abs_diff = 0.0
    for i in range(3):
        row = df.iloc[i]
        text = str(row["function_text"])
        cached_fp32 = torch.from_numpy(pool[i].astype(np.float32)).cuda()
        input = {
            "f": {
                "restype": torch.zeros(int(row["sequence_length"]), dtype=torch.long, device="cuda"),
            },
            "function_text": [text],
        }
        model._maybe_encode_text(input)
        online_fp32 = input["f"]["text_pool"][0]  # [768]
        diff = (online_fp32 - cached_fp32).abs().max().item()
        max_abs_diff = max(max_abs_diff, diff)
        # cosine similarity
        cos = torch.nn.functional.cosine_similarity(
            online_fp32.unsqueeze(0), cached_fp32.unsqueeze(0)
        ).item()
        print(
            f"[row {i}] acc={row['accession']}  max|online-cache|={diff:.3e}  cos_sim={cos:.6f}"
        )
        assert cos > 0.999, (
            f"online encoding diverges from cache (cos={cos}); "
            f"check tokenizer / dtype / truncation settings"
        )
    print(f"[e2e] online-vs-cache max abs diff = {max_abs_diff:.3e}")


def test_projection_is_no_op_on_real_pool():
    """The zero-init TextProjection must output 0 for a realistic (non-zero) pool."""
    print("\n[setup] projection on real pool vectors ...")
    pool = np.load(POOL_PATH, mmap_mode="r")
    model = build_model().cuda()
    proj = model.token_initializer.text_projection
    for i in [0, 100, 1000]:
        vec = torch.from_numpy(pool[i].astype(np.float32)).cuda().unsqueeze(0)
        bias = proj(vec)
        assert torch.all(bias == 0), (
            f"projection not zero at row {i}; max|bias|={bias.abs().max()}"
        )
        assert vec.abs().sum().item() > 0, "pool row should not be all zero"
    print("[e2e] zero-init TextProjection verified on 3 real pool rows")


def main():
    test_real_enzyme_row_with_precached_pool()
    test_real_enzyme_row_online_encoding()
    test_projection_is_no_op_on_real_pool()
    print("\nALL E2E REAL-DATA SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
