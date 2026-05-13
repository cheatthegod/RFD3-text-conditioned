#!/usr/bin/env python
"""Pre-cache PubMedBERT-large [CLS] pool vectors for the v2.0 dataset.

For 500K rows × 1024-d × fp16 = ~1 GB cache (vs the 256-d × 244K × fp16 = 125 MB v1.3 cache).
Per-token hidden_state cache (~125 GB) is NOT generated — instead, RFD3.forward
re-runs the encoder on-the-fly each step (BiomedBERT/PubMedBERT inference is ~5ms / sample).

Run on lthpc:
  CUDA_VISIBLE_DEVICES=0 python cache_text_features_v2.py \\
      --csv /data/workspace/caiqingran/protein_design_v2/data/train_v2_full.csv \\
      --output /data/workspace/caiqingran/protein_design_v2/data/text_pool_train_v2_full.npy \\
      --model microsoft/BiomedNLP-PubMedBERT-large-uncased-abstract \\
      --batch_size 64
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path,
                   help="CSV with example_id and function_text columns.")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--model", default="microsoft/BiomedNLP-PubMedBERT-large-uncased-abstract",
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--text_column", default="function_text")
    p.add_argument("--id_column", default="example_id")
    p.add_argument("--dtype", default="fp16", choices=("fp16", "fp32"))
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if args.text_column not in df.columns:
        raise ValueError(f"CSV missing {args.text_column!r}; cols={list(df.columns)}")
    texts = df[args.text_column].astype(str).fillna("").tolist()
    ids = df[args.id_column].astype(str).tolist()
    print(f"[load] {len(df):,} rows from {args.csv}", file=sys.stderr)

    # Strip user-site to avoid stale flash_attn_2_cuda from a global pip --user install
    # on lthpc that conflicts with the conda env's torch.
    sys.path = [p for p in sys.path if ".local" not in p]

    from transformers import AutoModel, AutoTokenizer

    print(f"[model] loading {args.model}", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, attn_implementation="eager")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[model] device={device}", file=sys.stderr)
    model = model.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)

    n = len(texts)
    hidden = int(model.config.hidden_size)
    out_dtype = np.float16 if args.dtype == "fp16" else np.float32
    pool = np.zeros((n, hidden), dtype=out_dtype)

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n, args.batch_size):
            batch = texts[i : i + args.batch_size]
            enc = tok(
                batch,
                padding="max_length",
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :]  # [B, hidden]
            pool[i : i + cls.shape[0]] = cls.float().cpu().numpy().astype(out_dtype)
            if i % (args.batch_size * 50) == 0 and i > 0:
                done = i + cls.shape[0]
                rate = done / max(time.time() - t0, 1)
                eta = (n - done) / max(rate, 1)
                print(
                    f"[encode] {done}/{n}  rate={rate:.0f}/s  eta={eta:.0f}s",
                    file=sys.stderr,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, pool)
    print(f"[OUT] {args.output}  shape={pool.shape}  dtype={pool.dtype}", file=sys.stderr)


if __name__ == "__main__":
    main()
