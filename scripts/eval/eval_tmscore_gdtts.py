#!/usr/bin/env python3
"""Compute TM-score and GDT-TS for three protein design groups (A_vanilla, C_v3_ft, D_retrieval).

For each predicted/GT pair:
  - Run TMalign, parse TM-score normalized by length of Chain_2 (GT).
  - GDT-TS:
      * For groups A and C: predicted is CA-only with same length and 1..L numbering as GT,
        but the predicted file is concatenated copies of the same L. We slice to the first
        L residues, then run `TMscore pred gt` which prints `GDT-TS-score= X.XXXX` directly.
      * For group D (different lengths between predicted neighbor and GT query): use TMalign
        rotation+alignment to compute GDT-TS manually.

Outputs metrics/tmscore_gdtts_three_group.json and prints summary table.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
METRICS_DIR = ROOT / "metrics"
GT_DIR = ROOT / "gt_pdbs_full"
OUT_PATH = METRICS_DIR / "tmscore_gdtts_three_group.json"

TMALIGN = "/home/ubuntu/.local/bin/TMalign"
TMSCORE = "/home/ubuntu/.local/bin/TMscore"


# ---------- helpers ----------
def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())


def slice_pdb_first_L_residues(src: Path, dst: Path, L: int) -> int:
    """Keep only ATOM lines with resseq in 1..L. Returns count of kept ATOM lines."""
    kept = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith("ATOM"):
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                if 1 <= resseq <= L:
                    fout.write(line)
                    kept += 1
            elif line.startswith(("TER", "END", "HEADER", "TITLE")):
                # skip — we'll add a single TER+END at the bottom
                continue
        fout.write("TER\nEND\n")
    return kept


def parse_tmalign_output(text: str) -> dict:
    out = {
        "L1": None, "L2": None, "aligned_len": None, "rmsd": None, "seq_id": None,
        "tm1": None, "tm2": None,
    }
    for line in text.splitlines():
        m = re.match(r"Length of Chain_1:\s*(\d+)", line)
        if m: out["L1"] = int(m.group(1)); continue
        m = re.match(r"Length of Chain_2:\s*(\d+)", line)
        if m: out["L2"] = int(m.group(1)); continue
        m = re.match(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+),\s*Seq_ID=n_identical/n_aligned=\s*([\d.]+)", line)
        if m:
            out["aligned_len"] = int(m.group(1))
            out["rmsd"] = float(m.group(2))
            out["seq_id"] = float(m.group(3))
            continue
        m = re.match(r"TM-score=\s*([\d.]+)\s*\(if normalized by length of Chain_1", line)
        if m: out["tm1"] = float(m.group(1)); continue
        m = re.match(r"TM-score=\s*([\d.]+)\s*\(if normalized by length of Chain_2", line)
        if m: out["tm2"] = float(m.group(1)); continue
    return out


def parse_tmscore_gdt(text: str) -> Optional[float]:
    for line in text.splitlines():
        m = re.match(r"GDT-TS-score=\s*([\d.]+)", line)
        if m:
            return float(m.group(1))
    return None


def run(cmd: list[str], timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# ---------- GDT-TS via TMalign rotation (for group D) ----------
def gdt_via_tmalign_rotation(pred_pdb: Path, gt_pdb: Path) -> Optional[float]:
    """Run TMalign with -m to get rotation matrix and the alignment block, then
    compute GDT-TS = mean of % aligned CA pairs within {1, 2, 4, 8} A.

    Strategy: TMalign prints aligned residue index pairs in `-m matrix.txt -outfmt 1`?
    Simpler: use `-o pref` (writes super.pdb_atm with rotated Chain_1 in MODEL 1, Chain_2 in MODEL 2).
    For a fair GDT-TS we need a 1:1 residue correspondence from the alignment. TMalign's
    super.pdb_atm contains exactly the aligned CA pairs from the two chains, in MODEL 1
    (rotated Chain_1) and MODEL 2 (Chain_2 in original frame). Pairs are emitted in same
    order with matching residue indices? Actually super.pdb_atm contains all residues, not
    just aligned ones.

    A robust route: parse the alignment text from TMalign stdout. TMalign prints three
    text lines:
        line A: Chain_1 sequence with gaps
        line B: marker (':' or '.' = aligned, ' ' = aligned but not in TM, '-' = ?)
        line C: Chain_2 sequence with gaps
    Aligned positions are where neither line A nor line C has '-'. Walk both chains'
    CA coordinates (rotated for Chain_1), pair them, count d <= {1,2,4,8} A.

    Implementation:
      - Run `TMalign pred gt -m mat.txt`
      - Parse rotation+translation from mat.txt
      - Read CA coords from pred (Chain_1) and gt (Chain_2) in input order
      - Parse alignment block from stdout (3 text lines after the legend)
      - Map gapped alignment back to chain residue indices, pair by position
      - Compute distances and GDT-TS
    """
    with tempfile.TemporaryDirectory() as td:
        mat_path = Path(td) / "mat.txt"
        proc = run([TMALIGN, str(pred_pdb), str(gt_pdb), "-m", str(mat_path)])
        if proc.returncode != 0:
            return None
        text = proc.stdout
        # Parse rotation matrix from mat.txt
        # Format:
        #  -------- The rotation matrix to rotate Chain_1 to Chain_2 ------
        #   m         t[m]        u[m][0]   u[m][1]   u[m][2]
        #   0     ...           ...        ...       ...
        #   1     ...
        #   2     ...
        if not mat_path.exists():
            return None
        mat_lines = mat_path.read_text().splitlines()
        rot = []
        trans = []
        for line in mat_lines:
            parts = line.split()
            if len(parts) == 5 and parts[0] in ("0", "1", "2"):
                try:
                    t, u0, u1, u2 = (float(x) for x in parts[1:])
                    trans.append(t)
                    rot.append((u0, u1, u2))
                except ValueError:
                    continue
        if len(rot) != 3 or len(trans) != 3:
            return None
        # Read CA coords from pred and gt, in the order they appear in the file (= alignment order).
        def read_ca(path: Path) -> list[tuple[float, float, float]]:
            coords = []
            opener = gzip.open if str(path).endswith(".gz") else open
            mode = "rt" if str(path).endswith(".gz") else "r"
            with opener(path, mode) as fh:
                seen_models = 0
                for line in fh:
                    if line.startswith("MODEL"):
                        seen_models += 1
                        if seen_models > 1:
                            break
                    if line.startswith("ENDMDL"):
                        break
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                        coords.append((x, y, z))
            return coords
        pred_ca = read_ca(pred_pdb)
        gt_ca = read_ca(gt_pdb)
        # Parse alignment block: locate the legend line, then take next 3 non-empty lines
        lines = text.splitlines()
        idx = None
        for i, line in enumerate(lines):
            if "denotes residue pairs" in line:
                idx = i
                break
        if idx is None:
            return None
        # The next 3 substantive lines after a possible blank are aln1, marker, aln2
        block = []
        for line in lines[idx + 1:]:
            if line.strip() == "":
                continue
            block.append(line)
            if len(block) == 3:
                break
        if len(block) < 3:
            return None
        aln1, _marker, aln2 = block[0], block[1], block[2]
        # Walk alignment, pair (rotated pred CA) with gt CA at aligned positions.
        pi = 0  # index into pred_ca
        gi = 0  # index into gt_ca
        pairs = []
        for c1, c2 in zip(aln1, aln2):
            p_has = c1 != "-"
            g_has = c2 != "-"
            if p_has and g_has:
                if pi < len(pred_ca) and gi < len(gt_ca):
                    pairs.append((pred_ca[pi], gt_ca[gi]))
                pi += 1
                gi += 1
            elif p_has:
                pi += 1
            elif g_has:
                gi += 1
        if not pairs:
            return None
        # Apply rotation+translation to pred CA, then compute distances to gt CA.
        # TMalign mat.txt: rotated = trans + rot * original
        L_target = len(gt_ca)  # GDT-TS denominator = length of reference (Chain_2)
        d_thresh = (1.0, 2.0, 4.0, 8.0)
        counts = [0, 0, 0, 0]
        for (px, py, pz), (gx, gy, gz) in pairs:
            rx = trans[0] + rot[0][0]*px + rot[0][1]*py + rot[0][2]*pz
            ry = trans[1] + rot[1][0]*px + rot[1][1]*py + rot[1][2]*pz
            rz = trans[2] + rot[2][0]*px + rot[2][1]*py + rot[2][2]*pz
            dx = rx - gx; dy = ry - gy; dz = rz - gz
            d = (dx*dx + dy*dy + dz*dz) ** 0.5
            for k, t in enumerate(d_thresh):
                if d <= t:
                    counts[k] += 1
        if L_target == 0:
            return None
        fracs = [c / L_target for c in counts]
        return sum(fracs) / 4.0


# ---------- per-group evaluation ----------
def eval_AC_entry(pred_path: Path, gt_path: Path, L_pred: int) -> dict:
    """For groups A/C: pred is concatenated copies of L. Slice to first L residues."""
    with tempfile.TemporaryDirectory() as td:
        pred_sliced = Path(td) / "pred.pdb"
        gt_unzipped = Path(td) / "gt.pdb"
        slice_pdb_first_L_residues(pred_path, pred_sliced, L_pred)
        decompress_gz(gt_path, gt_unzipped)

        # TMalign
        proc = run([TMALIGN, str(pred_sliced), str(gt_unzipped)])
        info = parse_tmalign_output(proc.stdout)

        # GDT-TS via TMscore (same length expected). If lengths differ TMscore still works
        # but residue numbering must match. Both files are numbered 1..L.
        gdt = None
        if info["L1"] == info["L2"]:
            proc2 = run([TMSCORE, str(pred_sliced), str(gt_unzipped)])
            gdt = parse_tmscore_gdt(proc2.stdout)
        if gdt is None:
            # Fall back to TMalign rotation method
            gdt = gdt_via_tmalign_rotation(pred_sliced, gt_unzipped)

        return {
            "tm_score": info["tm2"],
            "gdt_ts": gdt,
            "rmsd": info["rmsd"],
            "aligned_len": info["aligned_len"],
            "seq_id": info["seq_id"],
            "L_pred": info["L1"],
            "L_gt": info["L2"],
        }


def eval_D_entry(pred_path: Path, gt_path: Path) -> dict:
    """For group D: pred (.pdb.gz, neighbor) and gt (.pdb.gz, query). Different lengths."""
    with tempfile.TemporaryDirectory() as td:
        pred_unz = Path(td) / "pred.pdb"
        gt_unz = Path(td) / "gt.pdb"
        decompress_gz(pred_path, pred_unz)
        decompress_gz(gt_path, gt_unz)

        proc = run([TMALIGN, str(pred_unz), str(gt_unz)])
        info = parse_tmalign_output(proc.stdout)
        gdt = gdt_via_tmalign_rotation(pred_unz, gt_unz)
        return {
            "tm_score": info["tm2"],
            "gdt_ts": gdt,
            "rmsd": info["rmsd"],
            "aligned_len": info["aligned_len"],
            "seq_id": info["seq_id"],
            "L_pred": info["L1"],
            "L_gt": info["L2"],
        }


def acc_from_pdb_name(name: str) -> str:
    """___afdb_plddt____{ACC}__1_____.pdb -> ACC"""
    m = re.match(r"___afdb_plddt____([A-Z0-9]+)__1_____\.pdb$", name)
    return m.group(1) if m else name


def gt_path_for(acc: str) -> Path:
    return GT_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"


def summarize(rows: list[dict]) -> dict:
    tms = [r["tm_score"] for r in rows if r.get("tm_score") is not None]
    gdts = [r["gdt_ts"] for r in rows if r.get("gdt_ts") is not None]
    pass_tm = sum(1 for v in tms if v > 0.5)
    n = len(rows)
    pct = (100.0 * pass_tm / n) if n else 0.0
    s = {
        "n": n,
        "tm_median": statistics.median(tms) if tms else None,
        "tm_mean": statistics.mean(tms) if tms else None,
        "gdt_median": statistics.median(gdts) if gdts else None,
        "gdt_mean": statistics.mean(gdts) if gdts else None,
        "pass_tm_0.5": f"{pass_tm}/{n} ({pct:.0f}%)",
    }
    return s


def main():
    METRICS_DIR.mkdir(exist_ok=True)
    with open(METRICS_DIR / "sctm_A_vanilla.json") as f:
        A = json.load(f)
    with open(METRICS_DIR / "sctm_C_v3.json") as f:
        C = json.load(f)
    with open(METRICS_DIR / "sctm_D_retrieval.json") as f:
        D = json.load(f)
    with open(METRICS_DIR / "retrieval_top1_lddt.json") as f:
        retr = json.load(f)
    nb_to_val = {r["nb_acc"]: r["val_acc"] for r in retr}

    results = {"summary": {}, "per_protein": {"A_vanilla": [], "C_v3_ft": [], "D_retrieval": []}}

    # ----- Group A -----
    print("=== Group A_vanilla (n=20) ===", flush=True)
    A_dir = ROOT / "sanity_vanilla_clean"
    A_fallback = ROOT / "sanity_vanilla"
    for i, entry in enumerate(A["per_protein"], 1):
        pdb_name = entry["pdb"]
        L = entry["L"]
        acc = acc_from_pdb_name(pdb_name)
        pred = A_dir / pdb_name
        if not pred.exists():
            pred = A_fallback / pdb_name
        gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}/20] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True)
            continue
        try:
            r = eval_AC_entry(pred, gt, L)
            r["acc"] = acc
            results["per_protein"]["A_vanilla"].append(r)
        except Exception as e:
            print(f"  [{i}/20] {acc} ERROR: {e}", flush=True)
            continue
        if i % 5 == 0 or i == len(A["per_protein"]):
            print(f"  [{i}/20] {acc}: TM={r['tm_score']} GDT={r['gdt_ts']}", flush=True)

    # ----- Group C -----
    print("=== Group C_v3_ft (n=20) ===", flush=True)
    C_dir = ROOT / "sanity_v3_clean"
    for i, entry in enumerate(C["per_protein"], 1):
        pdb_name = entry["pdb"]
        L = entry["L"]
        acc = acc_from_pdb_name(pdb_name)
        pred = C_dir / pdb_name
        gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}/20] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True)
            continue
        try:
            r = eval_AC_entry(pred, gt, L)
            r["acc"] = acc
            results["per_protein"]["C_v3_ft"].append(r)
        except Exception as e:
            print(f"  [{i}/20] {acc} ERROR: {e}", flush=True)
            continue
        if i % 5 == 0 or i == len(C["per_protein"]):
            print(f"  [{i}/20] {acc}: TM={r['tm_score']} GDT={r['gdt_ts']}", flush=True)

    # ----- Group D -----
    print("=== Group D_retrieval (n=20) ===", flush=True)
    D_dir = ROOT / "retrieval_neighbors"
    for i, entry in enumerate(D["per_protein"], 1):
        nb_pdb = entry["pdb"]  # e.g. A1JP93.pdb.gz
        nb_acc = nb_pdb.split(".")[0]
        val_acc = nb_to_val.get(nb_acc)
        if val_acc is None:
            print(f"  [{i}/20] skip {nb_acc}: no val_acc mapping", flush=True)
            continue
        pred = D_dir / nb_pdb
        gt = gt_path_for(val_acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}/20] skip {nb_acc}->{val_acc}: pred={pred.exists()} gt={gt.exists()}", flush=True)
            continue
        try:
            r = eval_D_entry(pred, gt)
            r["nb_acc"] = nb_acc
            r["val_acc"] = val_acc
            results["per_protein"]["D_retrieval"].append(r)
        except Exception as e:
            print(f"  [{i}/20] {nb_acc}->{val_acc} ERROR: {e}", flush=True)
            continue
        if i % 5 == 0 or i == len(D["per_protein"]):
            print(f"  [{i}/20] {nb_acc}->{val_acc}: TM={r['tm_score']} GDT={r['gdt_ts']}", flush=True)

    # ----- summarize -----
    results["summary"]["A_vanilla"] = summarize(results["per_protein"]["A_vanilla"])
    results["summary"]["C_v3_ft"] = summarize(results["per_protein"]["C_v3_ft"])
    results["summary"]["D_retrieval"] = summarize(results["per_protein"]["D_retrieval"])

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT_PATH}\n")

    # ----- print summary table -----
    print("=== TM-score / GDT-TS three-group summary ===")
    print(f"{'Group':<13}{'n':>4}  {'TM(med)':>8}  {'TM(mean)':>9}  {'GDT-TS(med)':>12}  {'GDT-TS(mean)':>13}  {'Pass@TM>0.5':>12}")
    for grp_key, grp_label in (("A_vanilla", "A_vanilla"), ("C_v3_ft", "C_v3_ft"), ("D_retrieval", "D_retrieval")):
        s = results["summary"][grp_key]
        def f(x, fmt="6.3f"):
            return ("--" if x is None else format(x, fmt))
        print(f"{grp_label:<13}{s['n']:>4}  {f(s['tm_median']):>8}  {f(s['tm_mean']):>9}  {f(s['gdt_median']):>12}  {f(s['gdt_mean']):>13}  {s['pass_tm_0.5']:>12}")


if __name__ == "__main__":
    main()
