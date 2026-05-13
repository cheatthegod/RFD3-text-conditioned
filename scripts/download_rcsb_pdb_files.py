#!/usr/bin/env python
"""Download RCSB PDB structure files for the ProteinChat-style dataset.

Reads the parquet from build_rcsb_proteinchat_dataset.py, fetches
{pdb_id}.pdb.gz from RCSB into a flat directory, and adds a `path` column
pointing to the local file.

Run:
  python download_rcsb_pdb_files.py \
      --parquet /data/workspace/caiqingran/protein_design_v2/data_proteinchat/rcsb_proteinchat_full.parquet \
      --pdb_dir /data/workspace/caiqingran/protein_design_v2/data_proteinchat/pdb \
      --out     /data/workspace/caiqingran/protein_design_v2/data_proteinchat/rcsb_proteinchat_with_paths.parquet \
      --workers 16
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

URL = "https://files.rcsb.org/download/{pdb_id}.pdb.gz"


def download_one(pdb_id: str, target: Path, session: requests.Session, retry: int = 3) -> tuple[str, str | None]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1024:
        return pdb_id, str(target)
    url = URL.format(pdb_id=pdb_id.upper())
    last = None
    for attempt in range(retry):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200:
                tmp = target.with_suffix(target.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.rename(target)
                return pdb_id, str(target)
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(1 + attempt)
    return pdb_id, None  # caller will drop the row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", required=True, type=Path)
    p.add_argument("--pdb_dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    df = pd.read_parquet(args.parquet)
    print(f"[load] {len(df):,} rows", file=sys.stderr)

    unique_pdb_ids = df["pdb_id"].unique().tolist()
    print(f"[unique pdb_ids] {len(unique_pdb_ids):,}", file=sys.stderr)

    session = requests.Session()
    paths: dict[str, str | None] = {}
    n_done = 0
    n_ok = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                download_one,
                pid,
                args.pdb_dir / f"{pid.upper()}.pdb.gz",
                session,
            ): pid
            for pid in unique_pdb_ids
        }
        for fut in as_completed(futs):
            pid, p_local = fut.result()
            paths[pid] = p_local
            n_done += 1
            if p_local is not None:
                n_ok += 1
            if n_done % 1000 == 0:
                dt = time.time() - t0
                print(
                    f"  {n_done}/{len(unique_pdb_ids)}  ok={n_ok}  "
                    f"{dt:.0f}s  {n_done/max(dt,1):.0f}/s",
                    file=sys.stderr,
                )

    df["path"] = df["pdb_id"].map(paths)
    n_drop = (df["path"].isna()).sum()
    print(f"[drop] {n_drop:,} rows with failed download", file=sys.stderr)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    df.to_parquet(args.out, index=False)
    print(f"[OUT] {args.out}  rows={len(df):,}", file=sys.stderr)


if __name__ == "__main__":
    main()
