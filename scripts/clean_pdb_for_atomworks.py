#!/usr/bin/env python
"""Clean RCSB PDB files for atomworks ingestion.

Real PDB files contain ATOM (polymer) and HETATM (cofactors / ligands / water /
ions). atomworks's `MaskPolymerResiduesWithUnresolvedFrameAtoms` transform
fails on entries that have non-polymer residues mixed into a polymer chain (it
reports "operands could not be broadcast together with shape (1,) (0,)").

This script extracts only the ATOM lines for the requested chain, plus the
TER/END terminator, and writes a stripped .pdb.gz file. atomworks then sees a
clean single-chain protein with no surprises.

Input parquet/csv must have columns: pdb_id, chain, path  (path can be the EBI
mirror format `<div>/pdb<id>.ent.gz` or the HTTP format `<ID>.pdb.gz`).

Output: directory of cleaned .pdb.gz files plus updated CSV with new path column.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

STD_AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def clean_one(in_path: Path, out_path: Path, chain: str, force: bool = False) -> tuple[str, str | None]:
    """Read a PDB file (gzipped), keep only ATOM lines for the given chain (and
    TER/END), write a stripped .pdb.gz to out_path. Skips if up-to-date."""
    if not force and out_path.exists() and out_path.stat().st_size > 256:
        return str(in_path), str(out_path)
    if not in_path.exists():
        return str(in_path), None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_atom = 0
    n_res = 0
    last_resseq = None
    try:
        opener = gzip.open if str(in_path).endswith(".gz") else open
        with opener(in_path, "rt", encoding="latin-1") as fh, gzip.open(out_path, "wt") as out:
            for line in fh:
                if line.startswith("HEADER") or line.startswith("TITLE") or line.startswith("CRYST1") or line.startswith("MODEL"):
                    out.write(line)
                    continue
                if line.startswith("ATOM"):
                    # ATOM record fields (PDB spec): chain at col 22 (index 21).
                    if len(line) < 22:
                        continue
                    line_chain = line[21]
                    if line_chain != chain:
                        continue
                    resname = line[17:20].strip()
                    if resname not in STD_AA3:
                        continue
                    resseq = line[22:27]  # incl. icode
                    if resseq != last_resseq:
                        n_res += 1
                        last_resseq = resseq
                    n_atom += 1
                    out.write(line)
                elif line.startswith("TER"):
                    if len(line) >= 22 and line[21] == chain:
                        out.write(line)
                elif line.startswith("ENDMDL") or line.startswith("END"):
                    out.write(line)
                # silently drop HETATM / ANISOU / SIGATM / etc.
        if n_atom < 32 or n_res < 30:
            # Sanity guard: too few atoms means the chain wasn't actually present.
            try:
                out_path.unlink()
            except FileNotFoundError:
                pass
            return str(in_path), None
        return str(in_path), str(out_path)
    except Exception:  # noqa: BLE001
        try:
            out_path.unlink()
        except FileNotFoundError:
            pass
        return str(in_path), None


def derive_ebi_path(ebi_root: Path, pdb_id: str) -> Path:
    pdb_id = pdb_id.lower()
    div = pdb_id[1:3]
    return ebi_root / div / f"pdb{pdb_id}.ent.gz"


def derive_http_path(http_root: Path, pdb_id: str) -> Path:
    return http_root / f"{pdb_id.upper()}.pdb.gz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--out_csv", required=True, type=Path)
    p.add_argument("--clean_dir", required=True, type=Path)
    p.add_argument("--ebi_root", type=Path, default=None,
                   help="Root of EBI rsync mirror (with division subdirs).")
    p.add_argument("--http_root", type=Path, default=None,
                   help="Root of files.rcsb.org direct downloads.")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if not args.ebi_root and not args.http_root:
        raise SystemExit("Must specify at least one of --ebi_root / --http_root")

    if args.csv.suffix in (".parquet", ".pq"):
        df = pd.read_parquet(args.csv)
    else:
        df = pd.read_csv(args.csv)
    print(f"[load] {len(df):,} rows from {args.csv}", file=sys.stderr)

    args.clean_dir.mkdir(parents=True, exist_ok=True)

    def resolve_input(pdb_id: str) -> Path | None:
        # Prefer EBI (more reliable / complete), fall back to HTTP.
        if args.ebi_root is not None:
            p_ebi = derive_ebi_path(args.ebi_root, pdb_id)
            if p_ebi.exists():
                return p_ebi
        if args.http_root is not None:
            p_http = derive_http_path(args.http_root, pdb_id)
            if p_http.exists():
                return p_http
        return None

    tasks: list[tuple[Path, Path, str, str]] = []
    for _, row in df.iterrows():
        pid = str(row["pdb_id"]).lower()
        chain = str(row["chain"])
        in_path = resolve_input(pid)
        if in_path is None:
            continue  # skip rows w/o source file (yet)
        out_path = args.clean_dir / f"{pid}_{chain}.pdb.gz"
        tasks.append((in_path, out_path, chain, pid))
    print(f"[plan] cleaning {len(tasks):,} files", file=sys.stderr)

    n_done = 0
    n_ok = 0
    out_paths: dict[str, str] = {}  # pdb_id+chain -> clean path
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(clean_one, in_p, out_p, ch, args.force): (pid, ch)
            for in_p, out_p, ch, pid in tasks
        }
        for fut in as_completed(futs):
            pid, ch = futs[fut]
            _, out = fut.result()
            n_done += 1
            if out is not None:
                out_paths[f"{pid}_{ch}"] = out
                n_ok += 1
            if n_done % 5000 == 0:
                dt = time.time() - t0
                print(
                    f"  {n_done}/{len(tasks)}  ok={n_ok}  {dt:.0f}s  {n_done/max(dt,1):.0f}/s",
                    file=sys.stderr,
                )

    df["pdb_id_lower"] = df["pdb_id"].str.lower()
    df["clean_path"] = df.apply(lambda r: out_paths.get(f"{r['pdb_id_lower']}_{r['chain']}"), axis=1)
    n_keep = df["clean_path"].notna().sum()
    print(f"[done] {n_keep:,} rows have a cleaned path; dropping {len(df)-n_keep:,}", file=sys.stderr)
    df = df.dropna(subset=["clean_path"]).copy()
    df["path"] = df["clean_path"]
    df = df.drop(columns=["clean_path", "pdb_id_lower"])
    df.to_csv(args.out_csv, index=False)
    print(f"[OUT] {args.out_csv}  rows={len(df):,}", file=sys.stderr)


if __name__ == "__main__":
    main()
