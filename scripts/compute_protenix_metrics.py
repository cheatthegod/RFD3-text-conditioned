"""Compute aligned RMSD + lDDT for saved PDBs vs Protenix reference mmCIFs.

Uses Kabsch alignment of CA atoms. lDDT is alignment-free (CA distogram).
"""

from __future__ import annotations

import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdbio


PDB_DIR = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/logs/rfd3_protenix_sanity_clean/rollout_e580/pdb")
REF_DIR = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/datasets/protenix_sanity/mmcif_big")
OUT_CSV = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/logs/rfd3_protenix_sanity_clean/rollout_e580/rollout_metrics.csv")


def load_ca(path: Path, is_pdb: bool):
    if is_pdb:
        arr = pdbio.PDBFile.read(str(path)).get_structure(model=1)
    else:
        arr = pdbx.CIFFile.read(str(path)).block
        arr = pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1)
    mask = (arr.atom_name == "CA")
    return arr.coord[mask]


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[float, float]:
    """Returns (raw_rmsd, aligned_rmsd) for matched-length CA arrays."""
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    raw = float(np.sqrt(((P - Q) ** 2).sum(1).mean()))
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    P_rot = Pc @ R.T
    aln = float(np.sqrt(((P_rot - Qc) ** 2).sum(1).mean()))
    return raw, aln


def lddt_score(pred: np.ndarray, ref: np.ndarray, cutoff: float = 15.0,
               thresholds=(0.5, 1.0, 2.0, 4.0)) -> float:
    """Alignment-free Cα lDDT-like score (mean over thresholds)."""
    L = min(len(pred), len(ref))
    pred = pred[:L]; ref = ref[:L]
    Dp = np.linalg.norm(pred[:, None] - pred[None, :], axis=-1)
    Dr = np.linalg.norm(ref[:, None] - ref[None, :], axis=-1)
    mask = (Dr < cutoff) & (Dr > 1e-6) & ~np.eye(L, dtype=bool)
    if mask.sum() == 0:
        return 0.0
    diff = np.abs(Dp - Dr)
    scores = [(diff[mask] < t).mean() for t in thresholds]
    return float(np.mean(scores))


def process_one(pdb_path_str: str):
    p = Path(pdb_path_str)
    name = p.stem  # e.g. "148l_rep3"
    m = re.match(r"^([0-9a-zA-Z]+)_rep(\d+)$", name)
    if m is None:
        return None
    pdb_id, rep = m.group(1), int(m.group(2))
    ref = REF_DIR / f"{pdb_id}.cif"
    if not ref.exists():
        return None
    try:
        pred_ca = load_ca(p, is_pdb=True)
        ref_ca = load_ca(ref, is_pdb=False)
        L = min(len(pred_ca), len(ref_ca))
        pred_ca = pred_ca[:L]
        ref_ca = ref_ca[:L]
        if L < 30:
            return None
        raw, aln = kabsch_rmsd(pred_ca, ref_ca)
        lddt = lddt_score(pred_ca, ref_ca)
        return {
            "pdb_id": pdb_id, "rep": rep, "L": L,
            "rmsd_raw": raw, "rmsd_aligned": aln, "lddt": lddt,
            "pdb_path": str(p),
        }
    except Exception as e:
        print(f"  ERR {pdb_id}: {type(e).__name__}: {e}", flush=True)
        return None


def main():
    pdbs = sorted(PDB_DIR.glob("*.pdb"))
    print(f"Found {len(pdbs)} PDBs. Computing metrics...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(process_one, str(p)) for p in pdbs]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if r is not None:
                results.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(pdbs)}", flush=True)
    df = pd.DataFrame(results)
    print(f"DONE: n={len(df)}")
    if len(df) == 0:
        return
    df.to_csv(OUT_CSV, index=False)
    print(f"\n=== ROLLOUT SUMMARY (offline reconstruction) ===")
    print(f"n proteins (best rep saved): {len(df)}")
    print(f"rmsd_raw            mean: {df['rmsd_raw'].mean():.3f} A")
    print(f"rmsd_aligned        mean: {df['rmsd_aligned'].mean():.3f} A")
    print(f"rmsd_aligned        p10 : {df['rmsd_aligned'].quantile(0.1):.3f} A")
    print(f"rmsd_aligned        p50 : {df['rmsd_aligned'].quantile(0.5):.3f} A")
    print(f"rmsd_aligned        p90 : {df['rmsd_aligned'].quantile(0.9):.3f} A")
    print(f"lddt                mean: {df['lddt'].mean():.3f}")
    print(f"lddt                max : {df['lddt'].max():.3f}")
    print(f"lddt                min : {df['lddt'].min():.3f}")
    print(f"\nsaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
