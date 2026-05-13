"""Build the Protenix sanity-check dataset.

Inputs:
  pkl/*.pkl.gz  -- Protenix per-PDB pickles (each contains a biotite AtomArray).

Steps:
  1. Filter: protein chains only, single chain, length 80..384 aa, resolution <= 3.0 A.
  2. Convert AtomArray -> mmCIF (.cif.gz) compatible with atomworks GenericDFParser.
  3. Build CSV index suitable for StructuralDatasetWrapper:
       example_id, path, asym_id, asym_id_2 (= asym_id), function_text (empty), text_pool (= 0).
  4. Emit text_pool_<split>.npy of shape [N, 768] (all zeros) -- the "fixed embedding".

Output dir: datasets/protenix_sanity/{mmcif/, train.csv, val.csv, text_pool_train.npy, ...}.
"""

from __future__ import annotations

import sys, gzip, pickle, json, gzip as _gz
from pathlib import Path

# Protenix is needed to unpickle (it stores subclasses of biotite AtomArray).
sys.path.insert(0, "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/protenix")

import numpy as np
import pandas as pd
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/datasets/protenix_sanity")
PKL_DIR = ROOT / "pkl"
CIF_DIR = ROOT / "mmcif"
CIF_DIR.mkdir(parents=True, exist_ok=True)

MIN_L, MAX_L = 80, 384      # match RFD3 crop_size
MAX_RES = 3.0


def load_pkl(p: Path):
    with gzip.open(p, "rb") as f:
        return pickle.load(f)


def filter_aa(aa: struc.AtomArray) -> struc.AtomArray | None:
    """Keep only protein chains (Protenix tags chain_mol_type == 'protein')."""
    mt = aa.chain_mol_type if hasattr(aa, "chain_mol_type") else None
    if mt is None:
        return None
    keep = (np.asarray(mt) == "protein")
    aa2 = aa[keep]
    if len(aa2) == 0:
        return None
    return aa2


def write_cif(aa: struc.AtomArray, pdb_id: str, out: Path):
    """Write a clean biotite AtomArray (Protenix subclass loses coords on write)."""
    # Drop unresolved atoms (Protenix marks them is_resolved=False with coord=(0,0,0))
    if hasattr(aa, "is_resolved"):
        aa = aa[np.asarray(aa.is_resolved)]
    if len(aa) == 0:
        raise ValueError("no resolved atoms")
    # Build a clean biotite AtomArray (Protenix subclass has a write bug that
    # produces zero coords through pdbx.set_structure).
    clean = struc.AtomArray(len(aa))
    clean.coord = np.asarray(aa.coord, dtype=np.float32).copy()
    for fld in ["chain_id", "res_id", "res_name", "atom_name", "element", "b_factor", "hetero", "ins_code"]:
        if hasattr(aa, fld):
            setattr(clean, fld, np.asarray(getattr(aa, fld)).copy())
    # Pin occupancy=1.0; we already filtered to resolved atoms.
    clean.set_annotation("occupancy", np.ones(len(clean), dtype=np.float32))
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, clean, data_block=pdb_id.upper())
    cif.block["entry"] = pdbx.CIFCategory({"id": pdb_id.upper()})
    # biotite doesn't write B_iso_or_equiv by default — inject it so the
    # downstream atomworks SetOccToZeroOnBfactor transform finds b_factor.
    if hasattr(clean, "b_factor"):
        bvals = np.asarray(clean.b_factor, dtype=np.float32)
        cif.block["atom_site"]["B_iso_or_equiv"] = pdbx.CIFColumn(bvals.astype(str))
    cif.write(str(out))


def main():
    pkls = sorted(PKL_DIR.glob("*.pkl.gz"))
    print(f"Found {len(pkls)} pkl files", flush=True)
    rows = []
    skipped = {"no_protein": 0, "multi_chain": 0, "len": 0, "res": 0, "err": 0}

    for i, p in enumerate(pkls):
        try:
            d = load_pkl(p)
        except Exception:
            skipped["err"] += 1; continue
        res = d.get("resolution")
        if res is None or res > MAX_RES:
            skipped["res"] += 1; continue
        aa = filter_aa(d["atom_array"])
        if aa is None:
            skipped["no_protein"] += 1; continue
        # take the longest single protein chain (only count resolved CA atoms)
        chains = np.unique(aa.chain_id)
        ca_mask_full = (aa.atom_name == "CA")
        if hasattr(aa, "is_resolved"):
            ca_mask_full = ca_mask_full & np.asarray(aa.is_resolved)
        best_chain, best_L = None, 0
        for c in chains:
            L_c = int(((aa.chain_id == c) & ca_mask_full).sum())
            if L_c > best_L:
                best_chain, best_L = c, L_c
        if best_chain is None or best_L < MIN_L or best_L > MAX_L:
            skipped["len"] += 1; continue
        aa = aa[aa.chain_id == best_chain]
        L = best_L
        # write CIF
        pdb_id = d["pdb_id"].lower()
        out = CIF_DIR / f"{pdb_id}.cif"
        try:
            write_cif(aa, pdb_id, out)
        except Exception as e:
            skipped["err"] += 1; continue
        chain_id = chains[0]
        # atomworks asym_id format: "<chain>_<assembly>"
        asym = f"{chain_id}_1"
        ex_id = "{['protenix_sanity']}{" + pdb_id + "}{1}{[" + asym + "]}"
        rows.append({
            "example_id": ex_id,
            "path": str(out),
            "asym_id": asym,
            "asym_id_2": asym,
            "function_text": "",  # explicit empty -- fixed-null-embedding mode
            "L": L,
            "resolution": float(res),
            "pdb_id": pdb_id,
        })
        if (i + 1) % 50 == 0:
            print(f"  scanned {i+1}/{len(pkls)}  kept={len(rows)}  skipped={skipped}", flush=True)

    print(f"DONE: kept={len(rows)}  skipped={skipped}", flush=True)
    df = pd.DataFrame(rows)

    # 80/20 split (single seed, deterministic by pdb_id sort order)
    rng = np.random.default_rng(0)
    idx = np.arange(len(df)); rng.shuffle(idx)
    n_train = int(len(df) * 0.8)
    train_idx, val_idx = sorted(idx[:n_train].tolist()), sorted(idx[n_train:].tolist())
    train = df.iloc[train_idx].reset_index(drop=True)
    val   = df.iloc[val_idx].reset_index(drop=True)
    train.to_csv(ROOT / "train.csv", index=False)
    val.to_csv(ROOT / "val.csv", index=False)

    # Fixed null embeddings: shape [N, 768] all zeros, float16 (matches Prot2Text format)
    np.save(ROOT / "text_pool_train.npy", np.zeros((len(train), 768), dtype=np.float16))
    np.save(ROOT / "text_pool_val.npy",   np.zeros((len(val),   768), dtype=np.float16))

    print(f"  wrote train.csv ({len(train)})  val.csv ({len(val)})  text_pool_*.npy")


if __name__ == "__main__":
    main()
