#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARBONARA_ROOT = os.path.join(REPO_ROOT, "external_refs", "CARBonAra")
if CARBONARA_ROOT not in sys.path:
    sys.path.insert(0, CARBONARA_ROOT)

from carbonara import CARBonAra, imprint_sampling  # noqa: E402
from src.structure_io import read_pdb  # noqa: E402


AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")


def parse_int_list(text):
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_text_set(text):
    if not text:
        return set()
    return {x.strip().upper() for x in text.split(",") if x.strip()}


def load_polymer_residues(pdb_path, chain_id):
    structure = read_pdb(pdb_path)
    data = defaultdict(lambda: {"resname": None, "atoms": []})

    for idx in range(structure["xyz"].shape[0]):
        full_chain = structure["chain_name"][idx]
        short_chain = full_chain.split(":")[0]
        if short_chain != chain_id:
            continue
        if structure["het_flag"][idx] != "A":
            continue
        resname = structure["resname"][idx]
        if resname not in AA3_TO_AA1:
            continue
        resid = int(structure["resid"][idx])
        data[resid]["resname"] = resname
        data[resid]["atoms"].append(structure["xyz"][idx])

    residues = []
    for resid in sorted(data):
        coords = np.asarray(data[resid]["atoms"], dtype=np.float32)
        residues.append(
            {
                "resid": resid,
                "resname": data[resid]["resname"],
                "aa1": AA3_TO_AA1[data[resid]["resname"]],
                "center": coords.mean(axis=0),
            }
        )
    return residues


def load_ligand_atoms(pdb_path, ligand_names, chain_id=None):
    structure = read_pdb(pdb_path)
    xyz = []
    for idx in range(structure["xyz"].shape[0]):
        resname = structure["resname"][idx].upper()
        if resname not in ligand_names:
            continue
        if chain_id is not None:
            short_chain = structure["chain_name"][idx].split(":")[0]
            if short_chain != chain_id:
                continue
        xyz.append(structure["xyz"][idx])
    if not xyz:
        raise ValueError(f"No ligand atoms found for names: {sorted(ligand_names)}")
    return np.asarray(xyz, dtype=np.float32)


def min_distance(point, cloud):
    d = cloud - point.reshape(1, 3)
    return float(np.sqrt(np.min(np.sum(d * d, axis=1))))


def residue_distance(a, b):
    d = a["center"] - b["center"]
    return float(np.sqrt(np.sum(d * d)))


def select_second_shell(
    residues,
    ligand_atoms,
    catalytic_positions,
    first_shell_cutoff,
    second_shell_cutoff,
    max_positions,
):
    catalytic = {r["resid"]: r for r in residues if r["resid"] in catalytic_positions}
    if len(catalytic) != len(catalytic_positions):
        missing = sorted(set(catalytic_positions) - set(catalytic))
        raise ValueError(f"Missing catalytic positions in chain: {missing}")

    first_shell = set()
    for residue in residues:
        if residue["resid"] in catalytic_positions:
            continue
        lig_dist = min_distance(residue["center"], ligand_atoms)
        cat_dist = min(residue_distance(residue, catalytic[r]) for r in catalytic)
        if lig_dist <= first_shell_cutoff or cat_dist <= first_shell_cutoff:
            first_shell.add(residue["resid"])

    candidates = []
    for residue in residues:
        resid = residue["resid"]
        if resid in catalytic_positions or resid in first_shell:
            continue
        dist_first = min(
            (residue_distance(residue, r) for r in residues if r["resid"] in first_shell),
            default=math.inf,
        )
        dist_cat = min(residue_distance(residue, catalytic[r]) for r in catalytic)
        lig_dist = min_distance(residue["center"], ligand_atoms)
        if min(dist_first, dist_cat, lig_dist) > second_shell_cutoff:
            continue
        candidates.append(
            {
                **residue,
                "ligand_distance": lig_dist,
                "catalytic_distance": dist_cat,
                "first_shell_distance": dist_first,
            }
        )

    candidates.sort(
        key=lambda r: (
            min(r["ligand_distance"], r["catalytic_distance"], r["first_shell_distance"]),
            r["resid"],
        )
    )
    return first_shell, candidates[:max_positions]


def mean_abs_diff(a, b):
    return float(np.mean(np.abs(a - b)))


def top_mutations(apo_vec, holo_vec, wt_aa1, top_k):
    wt_idx = AA_ORDER.index(wt_aa1)
    diffs = []
    for idx, aa in enumerate(AA_ORDER):
        if aa == wt_aa1:
            continue
        score = float(holo_vec[idx] - apo_vec[idx])
        diffs.append((aa, score, float(holo_vec[idx]), float(apo_vec[idx])))
    diffs.sort(key=lambda x: x[1], reverse=True)
    top = diffs[:top_k]
    wt_scores = {
        "wt_holo": float(holo_vec[wt_idx]),
        "wt_apo": float(apo_vec[wt_idx]),
    }
    return top, wt_scores


def run_prediction(model, pdb_path, design_positions, num_sequences, imprint_ratio, ignored_aas, device):
    sequences, scores, pssm, _ = imprint_sampling(
        carbonara=model,
        pdb_filepath=pdb_path,
        num_sample=num_sequences,
        imprint_ratio=imprint_ratio,
        b_sampled=True,
        unknown_positions=design_positions,
        ignored_amino_acids=ignored_aas,
        ignore_hetatm=False,
        ignore_wat=False,
    )
    return {
        "sequences": sequences,
        "scores": scores.tolist(),
        "pssm": pssm.tolist(),
    }


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Minimal apo/holo second-shell design workflow with CARBonAra."
    )
    parser.add_argument("--apo-pdb", required=True, help="Apo structure PDB path.")
    parser.add_argument("--holo-pdb", required=True, help="Holo structure PDB path.")
    parser.add_argument("--chain", required=True, help="Target protein chain ID, e.g. A.")
    parser.add_argument(
        "--catalytic-positions",
        required=True,
        help="Comma-separated residue indices of catalytic residues in the target chain.",
    )
    parser.add_argument(
        "--ligand-names",
        required=True,
        help="Comma-separated ligand/cofactor residue names in the holo PDB, e.g. FAD,HEM,SO4.",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--num-sequences", type=int, default=16)
    parser.add_argument("--imprint-ratio", type=float, default=0.5)
    parser.add_argument("--first-shell-cutoff", type=float, default=6.0)
    parser.add_argument("--second-shell-cutoff", type=float, default=10.0)
    parser.add_argument("--max-design-positions", type=int, default=6)
    parser.add_argument("--top-mutations-per-site", type=int, default=3)
    parser.add_argument("--ignored-aas", default="C")
    return parser


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    catalytic_positions = parse_int_list(args.catalytic_positions)
    ligand_names = parse_text_set(args.ligand_names)
    ignored_aas = [aa for aa in args.ignored_aas.split(",") if aa]

    residues = load_polymer_residues(args.holo_pdb, args.chain)
    ligand_atoms = load_ligand_atoms(args.holo_pdb, ligand_names)
    first_shell, second_shell = select_second_shell(
        residues=residues,
        ligand_atoms=ligand_atoms,
        catalytic_positions=catalytic_positions,
        first_shell_cutoff=args.first_shell_cutoff,
        second_shell_cutoff=args.second_shell_cutoff,
        max_positions=args.max_design_positions,
    )

    if not second_shell:
        raise RuntimeError("No second-shell candidates found with current cutoffs.")

    design_positions = [r["resid"] for r in second_shell]
    model = CARBonAra(device_name=args.device)
    apo_pred = run_prediction(
        model, args.apo_pdb, design_positions, args.num_sequences, args.imprint_ratio, ignored_aas, args.device
    )
    holo_pred = run_prediction(
        model, args.holo_pdb, design_positions, args.num_sequences, args.imprint_ratio, ignored_aas, args.device
    )

    apo_pssm = np.asarray(apo_pred["pssm"], dtype=np.float32)
    holo_pssm = np.asarray(holo_pred["pssm"], dtype=np.float32)
    all_residues = load_polymer_residues(args.holo_pdb, args.chain)
    aa_by_resid = {r["resid"]: r["aa1"] for r in all_residues}

    rows = []
    for resid in design_positions:
        idx = resid - 1
        if idx < 0 or idx >= apo_pssm.shape[0] or idx >= holo_pssm.shape[0]:
            raise IndexError(f"Residue index {resid} is outside CARBonAra output range.")
        wt_aa1 = aa_by_resid[resid]
        top, wt_scores = top_mutations(
            apo_vec=apo_pssm[idx],
            holo_vec=holo_pssm[idx],
            wt_aa1=wt_aa1,
            top_k=args.top_mutations_per_site,
        )
        second_shell_meta = next(r for r in second_shell if r["resid"] == resid)
        rows.append(
            {
                "resid": resid,
                "wt_aa": wt_aa1,
                "mean_abs_shift": mean_abs_diff(apo_pssm[idx], holo_pssm[idx]),
                "ligand_distance": round(second_shell_meta["ligand_distance"], 3),
                "catalytic_distance": round(second_shell_meta["catalytic_distance"], 3),
                "first_shell_distance": round(second_shell_meta["first_shell_distance"], 3),
                "wt_holo": round(wt_scores["wt_holo"], 6),
                "wt_apo": round(wt_scores["wt_apo"], 6),
                "top_mutations": ";".join(f"{aa}:{delta:.4f}" for aa, delta, _, _ in top),
            }
        )

    summary = {
        "apo_pdb": args.apo_pdb,
        "holo_pdb": args.holo_pdb,
        "chain": args.chain,
        "catalytic_positions": catalytic_positions,
        "ligand_names": sorted(ligand_names),
        "first_shell_positions": sorted(first_shell),
        "second_shell_positions": design_positions,
        "apo_sequences": apo_pred["sequences"],
        "holo_sequences": holo_pred["sequences"],
        "apo_scores": apo_pred["scores"],
        "holo_scores": holo_pred["scores"],
    }

    save_json(os.path.join(args.output_dir, "design_summary.json"), summary)
    save_csv(
        os.path.join(args.output_dir, "position_ranking.csv"),
        rows,
        [
            "resid",
            "wt_aa",
            "mean_abs_shift",
            "ligand_distance",
            "catalytic_distance",
            "first_shell_distance",
            "wt_holo",
            "wt_apo",
            "top_mutations",
        ],
    )


if __name__ == "__main__":
    main()
