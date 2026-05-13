#!/usr/bin/env python
"""Build a quality-filtered ~130K subset of the combined v2 dataset.

Strategy:
- AFDB rows: rank by mean_plDDT (already filtered to > 70 / frac<50<0.2 in v2),
  keep top-N by mean_plDDT
- RCSB rows: rank by resolution (lower = better), keep top-M by resolution.
  Rows missing resolution kept after the resolution-having ones.

Output: train_combined_v3.csv (subset), with reindexed text_pool cache aligned to v3.
val/test unchanged from v2 (they're used as held-out).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combined_v2_csv", required=True, type=Path)
    p.add_argument("--combined_v2_pool", required=True, type=Path)
    p.add_argument("--afdb_plddt_parquet", required=True, type=Path,
                   help="path to afdb_plddt.parquet (per-accession plDDT stats)")
    p.add_argument("--rcsb_full_parquet", required=True, type=Path,
                   help="path to rcsb_proteinchat_full.parquet (with resolution)")
    p.add_argument("--out_csv", required=True, type=Path)
    p.add_argument("--out_pool", required=True, type=Path)
    p.add_argument("--n_afdb", type=int, default=60000)
    p.add_argument("--n_rcsb", type=int, default=70000)
    args = p.parse_args()

    df = pd.read_csv(args.combined_v2_csv)
    pool = np.load(args.combined_v2_pool)
    print(f"[load] combined_v2 train: {len(df):,} rows, pool: {pool.shape}", file=sys.stderr)

    afdb_plddt = pd.read_parquet(args.afdb_plddt_parquet)
    rcsb_full = pd.read_parquet(args.rcsb_full_parquet)
    print(f"[load] afdb_plddt: {len(afdb_plddt):,}  rcsb_full: {len(rcsb_full):,}", file=sys.stderr)

    # Map accession -> mean_plddt
    plddt_map = dict(zip(afdb_plddt["accession"], afdb_plddt["mean_plddt"]))
    res_map = dict(zip(rcsb_full["pdb_id"].str.lower(), rcsb_full["resolution"]))

    # Sort AFDB rows by mean_plddt desc, keep top n_afdb
    afdb_mask = df["source"] == "afdb_plddt_filtered"
    rcsb_mask = df["source"] == "rcsb_pdb"
    df_afdb = df[afdb_mask].copy()
    df_rcsb = df[rcsb_mask].copy()
    df_afdb["mean_plddt"] = df_afdb["accession_or_id"].map(plddt_map)
    df_afdb = df_afdb.sort_values("mean_plddt", ascending=False)
    df_afdb_kept = df_afdb.head(args.n_afdb).copy()
    print(
        f"[afdb] kept top {len(df_afdb_kept):,} by mean_plDDT  "
        f"(min={df_afdb_kept['mean_plddt'].min():.1f} max={df_afdb_kept['mean_plddt'].max():.1f})",
        file=sys.stderr,
    )

    df_rcsb["resolution"] = df_rcsb["accession_or_id"].str.lower().map(res_map)
    # Lower resolution = better. NaN goes last.
    df_rcsb = df_rcsb.sort_values("resolution", ascending=True, na_position="last")
    df_rcsb_kept = df_rcsb.head(args.n_rcsb).copy()
    print(
        f"[rcsb] kept top {len(df_rcsb_kept):,} by resolution  "
        f"(min={df_rcsb_kept['resolution'].min():.2f} max={df_rcsb_kept['resolution'].max():.2f})",
        file=sys.stderr,
    )

    df_v3 = pd.concat([df_afdb_kept, df_rcsb_kept], ignore_index=True)
    df_v3 = df_v3.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle
    df_v3 = df_v3.drop(columns=[c for c in ["mean_plddt", "resolution"] if c in df_v3.columns])
    print(f"[combined_v3] {len(df_v3):,} rows", file=sys.stderr)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_v3.to_csv(args.out_csv, index=False)
    print(f"[OUT csv] {args.out_csv}", file=sys.stderr)

    # Reindex pool to match v3 row order.
    eid_to_old = {eid: i for i, eid in enumerate(df["example_id"])}
    new_idx = df_v3["example_id"].map(eid_to_old)
    if new_idx.isna().any():
        raise SystemExit("Some v3 example_ids not found in v2 (shouldn't happen)")
    new_idx = new_idx.astype(int).values
    pool_v3 = pool[new_idx]
    np.save(args.out_pool, pool_v3)
    print(f"[OUT pool] {args.out_pool}  shape={pool_v3.shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
