#!/usr/bin/env python
"""Update combined train/val/test CSVs with cleaned RCSB PDB paths.

Inputs:
  combined_full.parquet     : the combined dataset (AFDB-filtered + RCSB)
  rcsb_proteinchat_cleaned.csv : RCSB rows with cleaned `path` column

For RCSB rows in combined: replace `path` with the cleaned path. AFDB rows untouched.
Drops RCSB rows whose cleaned file isn't present (incremental coverage).

Output: refreshed combined_full + train/val/test CSVs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combined_parquet", required=True, type=Path)
    p.add_argument("--rcsb_cleaned_csv", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    args = p.parse_args()

    combined = pd.read_parquet(args.combined_parquet)
    rcsb_clean = pd.read_csv(args.rcsb_cleaned_csv)
    print(
        f"[load] combined={len(combined):,}  rcsb_clean={len(rcsb_clean):,}",
        file=sys.stderr,
    )

    # Build map: pdb_id+chain -> cleaned path.
    # In rcsb_proteinchat_cleaned, the path is already the cleaned one.
    rcsb_clean["key"] = rcsb_clean["pdb_id"].str.lower() + "_" + rcsb_clean["chain"].astype(str)
    clean_paths = dict(zip(rcsb_clean["key"], rcsb_clean["path"]))
    print(f"[map] {len(clean_paths):,} cleaned RCSB entries", file=sys.stderr)

    # Apply to combined.
    is_rcsb = combined["source"] == "rcsb_pdb"
    n_rcsb = is_rcsb.sum()
    combined["key"] = combined["accession_or_id"].str.lower() + "_" + combined["chain"].astype(str)

    new_paths = combined["key"].map(clean_paths)
    # For RCSB rows: replace path with cleaned (or NaN if not available).
    combined.loc[is_rcsb, "path"] = new_paths[is_rcsb]
    n_drop_rcsb = (is_rcsb & combined["path"].isna()).sum()
    print(
        f"[rcsb] of {n_rcsb:,} RCSB rows, {n_rcsb - n_drop_rcsb:,} have cleaned paths "
        f"({(n_rcsb - n_drop_rcsb)/max(n_rcsb,1)*100:.1f}%); dropping {n_drop_rcsb:,}",
        file=sys.stderr,
    )
    # Drop RCSB rows without cleaned files.
    combined = combined.dropna(subset=["path"]).copy()
    combined = combined.drop(columns=["key"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = args.out_dir / "combined_full_v2.parquet"
    combined.to_parquet(out_pq, index=False)
    print(f"[OUT] {out_pq}  rows={len(combined):,}", file=sys.stderr)

    for split in ("train", "val", "test"):
        sub = combined[combined["source_split"] == split].copy()
        out_csv = args.out_dir / f"{split}_combined_v2.csv"
        sub.to_csv(out_csv, index=False)
        n_a = (sub["source"] == "afdb_plddt_filtered").sum()
        n_r = (sub["source"] == "rcsb_pdb").sum()
        print(
            f"[OUT] {out_csv}  rows={len(sub):,}  (afdb={n_a:,} rcsb={n_r:,})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
