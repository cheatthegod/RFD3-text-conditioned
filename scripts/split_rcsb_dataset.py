#!/usr/bin/env python
"""Split the RCSB ProteinChat-style dataset into train/val/test.

Strategy: deterministic SHA1-based hash on pdb_id (5-char base, lowercase).
This is reproducible and roughly uniform.

Defaults: 90% train / 5% val / 5% test (~120K / 6K / 6K typical).

Output: three CSVs with columns example_id, pdb_id, chain, path, sequence_length, function_text, source_split.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd


def hash_split(pdb_id: str) -> str:
    h = int(hashlib.sha1(pdb_id.encode("utf-8")).hexdigest(), 16) % 1000
    if h < 50:
        return "test"
    if h < 100:
        return "val"
    return "train"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", required=True, type=Path,
                   help="Either the raw `rcsb_proteinchat_full.parquet` or the with_paths variant.")
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--pdb_dir", type=Path, default=None,
                   help="If `path` column is absent in the parquet, derive it as {pdb_dir}/{PDBID}.pdb.gz")
    args = p.parse_args()

    df = pd.read_parquet(args.parquet)
    print(f"[load] {len(df):,} rows", file=sys.stderr)

    if "path" not in df.columns:
        if args.pdb_dir is None:
            raise ValueError("parquet has no `path` column and --pdb_dir was not provided")
        df["path"] = df["pdb_id"].apply(
            lambda pid: str(args.pdb_dir / f"{pid.upper()}.pdb.gz")
        )

    # Compute split.
    df["source_split"] = df["pdb_id"].apply(hash_split)
    df["source"] = "rcsb_pdb"

    cols = [
        "example_id", "pdb_id", "chain", "path",
        "sequence_length", "function_text",
        "source", "source_split",
    ]
    df = df[cols]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_pq = args.out_dir / "rcsb_proteinchat.parquet"
    df.to_parquet(full_pq, index=False)
    print(f"[OUT] {full_pq}  rows={len(df):,}", file=sys.stderr)

    for split in ("train", "val", "test"):
        sub = df[df["source_split"] == split].copy()
        out_csv = args.out_dir / f"{split}_rcsb.csv"
        sub.to_csv(out_csv, index=False)
        print(f"[OUT] {out_csv}  rows={len(sub):,}", file=sys.stderr)


if __name__ == "__main__":
    main()
