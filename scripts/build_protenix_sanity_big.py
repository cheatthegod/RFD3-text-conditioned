"""Parallel build of the 14K-PDB Protenix sanity dataset.

Reads pkl_big/*.pkl.gz, filters protein single-chain length-bounded structures,
writes mmcif_big/*.cif and a fresh train/val.csv split + zero text_pool.npy.

Uses multiprocessing for the pickle->cif conversion (each worker handles
a slice of files).
"""

from __future__ import annotations

import sys, gzip, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/protenix")

import numpy as np
import pandas as pd
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/datasets/protenix_sanity")
PKL_DIR = ROOT / "pkl_big"
CIF_DIR = ROOT / "mmcif_big"
CIF_DIR.mkdir(parents=True, exist_ok=True)

MIN_L, MAX_L = 80, 384
MAX_RES = 2.5


def write_cif(aa: struc.AtomArray, pdb_id: str, out: Path):
    if hasattr(aa, "is_resolved"):
        aa = aa[np.asarray(aa.is_resolved)]
    if len(aa) == 0:
        raise ValueError("no resolved atoms")
    clean = struc.AtomArray(len(aa))
    clean.coord = np.asarray(aa.coord, dtype=np.float32).copy()
    for fld in ["chain_id", "res_id", "res_name", "atom_name", "element", "b_factor", "hetero", "ins_code"]:
        if hasattr(aa, fld):
            setattr(clean, fld, np.asarray(getattr(aa, fld)).copy())
    clean.set_annotation("occupancy", np.ones(len(clean), dtype=np.float32))
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, clean, data_block=pdb_id.upper())
    cif.block["entry"] = pdbx.CIFCategory({"id": pdb_id.upper()})
    if hasattr(clean, "b_factor"):
        bvals = np.asarray(clean.b_factor, dtype=np.float32)
        cif.block["atom_site"]["B_iso_or_equiv"] = pdbx.CIFColumn(bvals.astype(str))
    cif.write(str(out))


def process_one(pkl_path_str: str):
    sys.path.insert(0, "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/protenix")
    p = Path(pkl_path_str)
    try:
        with gzip.open(p, "rb") as f:
            d = pickle.load(f)
        res = d.get("resolution")
        if res is None or res > MAX_RES:
            return ("skip_res", None)
        aa = d["atom_array"]
        if not hasattr(aa, "chain_mol_type"):
            return ("skip_no_protein", None)
        keep = (np.asarray(aa.chain_mol_type) == "protein")
        if keep.sum() == 0:
            return ("skip_no_protein", None)
        aa = aa[keep]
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
            return ("skip_len", None)
        aa = aa[aa.chain_id == best_chain]
        L = best_L
        pdb_id = d["pdb_id"].lower()
        out = CIF_DIR / f"{pdb_id}.cif"
        if not out.exists():
            write_cif(aa, pdb_id, out)
        asym = f"{best_chain}_1"
        # NOTE: the trailing `{[]}` portion of the example-id is eval()'d by
        # atomworks.parse_example_id as a Python list literal. Quote the asym
        # so it parses as a string rather than an undefined identifier.
        ex_id = "{['protenix_sanity']}{" + pdb_id + "}{1}{['" + asym + "']}"
        return ("ok", {
            "example_id": ex_id, "path": str(out),
            "asym_id": asym, "asym_id_2": asym,
            "function_text": "", "L": L,
            "resolution": float(res), "pdb_id": pdb_id,
        })
    except Exception as e:
        return (f"err_{type(e).__name__}", None)


def main(n_workers=16):
    pkls = sorted(PKL_DIR.glob("*.pkl.gz"))
    print(f"Found {len(pkls)} pkl files. Spawning {n_workers} workers...", flush=True)
    rows, skipped = [], {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(process_one, str(p)) for p in pkls]
        for i, fut in enumerate(as_completed(futs)):
            tag, row = fut.result()
            if tag == "ok":
                rows.append(row)
            else:
                skipped[tag] = skipped.get(tag, 0) + 1
            if (i + 1) % 500 == 0:
                print(f"  done {i+1}/{len(pkls)}  kept={len(rows)}  skipped={skipped}", flush=True)
    print(f"DONE: kept={len(rows)}  skipped={skipped}", flush=True)

    df = pd.DataFrame(rows).sort_values("pdb_id").reset_index(drop=True)
    rng = np.random.default_rng(0)
    idx = np.arange(len(df)); rng.shuffle(idx)
    n_train = int(len(df) * 0.95)  # keep 5% for val
    train_idx, val_idx = sorted(idx[:n_train].tolist()), sorted(idx[n_train:].tolist())
    train = df.iloc[train_idx].reset_index(drop=True)
    val   = df.iloc[val_idx].reset_index(drop=True)
    train.to_csv(ROOT / "train_big.csv", index=False)
    val.to_csv(ROOT / "val_big.csv", index=False)
    np.save(ROOT / "text_pool_train_big.npy", np.zeros((len(train), 768), dtype=np.float16))
    np.save(ROOT / "text_pool_val_big.npy",   np.zeros((len(val),   768), dtype=np.float16))
    print(f"  wrote train_big.csv ({len(train)})  val_big.csv ({len(val)})  text_pool_*_big.npy")


if __name__ == "__main__":
    main()
