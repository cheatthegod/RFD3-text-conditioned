#!/usr/bin/env python3
"""Compute TM-score and GDT-TS for FOUR protein design groups (A_vanilla, C_v3_ft, V4_v4_ft, D_retrieval).

Adapted from eval_tmscore_gdtts.py. Adds V4_v4_ft group whose predicted PDBs live under
``sanity_v4_clean/`` and which is targeted at the same set of ACCs from sctm_v4.json.

Output: metrics/tmscore_gdtts_four_group.json
"""
from __future__ import annotations

import gzip
import json
import re
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
METRICS_DIR = ROOT / "metrics"
GT_DIR = ROOT / "gt_pdbs_full"
OUT_PATH = METRICS_DIR / "tmscore_gdtts_four_group.json"

TMALIGN = "/home/ubuntu/.local/bin/TMalign"
TMSCORE = "/home/ubuntu/.local/bin/TMscore"


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())


def slice_pdb_first_L_residues(src: Path, dst: Path, L: int) -> int:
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
                continue
        fout.write("TER\nEND\n")
    return kept


def parse_tmalign_output(text: str) -> dict:
    out = {"L1": None, "L2": None, "aligned_len": None, "rmsd": None, "seq_id": None, "tm1": None, "tm2": None}
    for line in text.splitlines():
        m = re.match(r"Length of Chain_1:\s*(\d+)", line)
        if m: out["L1"] = int(m.group(1)); continue
        m = re.match(r"Length of Chain_2:\s*(\d+)", line)
        if m: out["L2"] = int(m.group(1)); continue
        m = re.match(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+),\s*Seq_ID=n_identical/n_aligned=\s*([\d.]+)", line)
        if m:
            out["aligned_len"] = int(m.group(1)); out["rmsd"] = float(m.group(2)); out["seq_id"] = float(m.group(3))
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


def gdt_via_tmalign_rotation(pred_pdb: Path, gt_pdb: Path) -> Optional[float]:
    with tempfile.TemporaryDirectory() as td:
        mat_path = Path(td) / "mat.txt"
        proc = run([TMALIGN, str(pred_pdb), str(gt_pdb), "-m", str(mat_path)])
        if proc.returncode != 0:
            return None
        text = proc.stdout
        if not mat_path.exists():
            return None
        rot = []; trans = []
        for line in mat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[0] in ("0", "1", "2"):
                try:
                    t, u0, u1, u2 = (float(x) for x in parts[1:])
                    trans.append(t); rot.append((u0, u1, u2))
                except ValueError:
                    continue
        if len(rot) != 3 or len(trans) != 3:
            return None

        def read_ca(path: Path) -> list[tuple[float, float, float]]:
            coords = []
            opener = gzip.open if str(path).endswith(".gz") else open
            mode = "rt" if str(path).endswith(".gz") else "r"
            with opener(path, mode) as fh:
                seen = 0
                for line in fh:
                    if line.startswith("MODEL"):
                        seen += 1
                        if seen > 1:
                            break
                    if line.startswith("ENDMDL"):
                        break
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                        coords.append((x, y, z))
            return coords

        pred_ca = read_ca(pred_pdb); gt_ca = read_ca(gt_pdb)
        lines = text.splitlines(); idx = None
        for i, line in enumerate(lines):
            if "denotes residue pairs" in line:
                idx = i; break
        if idx is None:
            return None
        block = []
        for line in lines[idx + 1:]:
            if line.strip() == "":
                continue
            block.append(line)
            if len(block) == 3:
                break
        if len(block) < 3:
            return None
        aln1, _marker, aln2 = block
        pi = gi = 0; pairs = []
        for c1, c2 in zip(aln1, aln2):
            p_has = c1 != "-"; g_has = c2 != "-"
            if p_has and g_has:
                if pi < len(pred_ca) and gi < len(gt_ca):
                    pairs.append((pred_ca[pi], gt_ca[gi]))
                pi += 1; gi += 1
            elif p_has:
                pi += 1
            elif g_has:
                gi += 1
        if not pairs:
            return None
        L_target = len(gt_ca)
        if L_target == 0:
            return None
        counts = [0, 0, 0, 0]
        for (px, py, pz), (gx, gy, gz) in pairs:
            rx = trans[0] + rot[0][0]*px + rot[0][1]*py + rot[0][2]*pz
            ry = trans[1] + rot[1][0]*px + rot[1][1]*py + rot[1][2]*pz
            rz = trans[2] + rot[2][0]*px + rot[2][1]*py + rot[2][2]*pz
            d = ((rx - gx)**2 + (ry - gy)**2 + (rz - gz)**2) ** 0.5
            for k, t in enumerate((1.0, 2.0, 4.0, 8.0)):
                if d <= t:
                    counts[k] += 1
        return sum(c / L_target for c in counts) / 4.0


def eval_AC_entry(pred_path: Path, gt_path: Path, L_pred: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        pred_sliced = Path(td) / "pred.pdb"
        gt_unzipped = Path(td) / "gt.pdb"
        slice_pdb_first_L_residues(pred_path, pred_sliced, L_pred)
        decompress_gz(gt_path, gt_unzipped)
        proc = run([TMALIGN, str(pred_sliced), str(gt_unzipped)])
        info = parse_tmalign_output(proc.stdout)
        gdt = None
        if info["L1"] == info["L2"]:
            proc2 = run([TMSCORE, str(pred_sliced), str(gt_unzipped)])
            gdt = parse_tmscore_gdt(proc2.stdout)
        if gdt is None:
            gdt = gdt_via_tmalign_rotation(pred_sliced, gt_unzipped)
        return {
            "tm_score": info["tm2"], "gdt_ts": gdt, "rmsd": info["rmsd"],
            "aligned_len": info["aligned_len"], "seq_id": info["seq_id"],
            "L_pred": info["L1"], "L_gt": info["L2"],
        }


def eval_D_entry(pred_path: Path, gt_path: Path) -> dict:
    with tempfile.TemporaryDirectory() as td:
        pred_unz = Path(td) / "pred.pdb"; gt_unz = Path(td) / "gt.pdb"
        decompress_gz(pred_path, pred_unz); decompress_gz(gt_path, gt_unz)
        proc = run([TMALIGN, str(pred_unz), str(gt_unz)])
        info = parse_tmalign_output(proc.stdout)
        gdt = gdt_via_tmalign_rotation(pred_unz, gt_unz)
        return {
            "tm_score": info["tm2"], "gdt_ts": gdt, "rmsd": info["rmsd"],
            "aligned_len": info["aligned_len"], "seq_id": info["seq_id"],
            "L_pred": info["L1"], "L_gt": info["L2"],
        }


def acc_from_pdb_name(name: str) -> str:
    m = re.match(r"___afdb_plddt____([A-Z0-9]+)__1_____\.pdb$", name)
    return m.group(1) if m else name


def gt_path_for(acc: str) -> Path:
    return GT_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"


def summarize(rows: list[dict]) -> dict:
    tms = [r["tm_score"] for r in rows if r.get("tm_score") is not None]
    gdts = [r["gdt_ts"] for r in rows if r.get("gdt_ts") is not None]
    pass_tm = sum(1 for v in tms if v > 0.5); n = len(rows)
    pct = (100.0 * pass_tm / n) if n else 0.0
    return {
        "n": n,
        "tm_median": statistics.median(tms) if tms else None,
        "tm_mean": statistics.mean(tms) if tms else None,
        "gdt_median": statistics.median(gdts) if gdts else None,
        "gdt_mean": statistics.mean(gdts) if gdts else None,
        "pass_tm_0.5": f"{pass_tm}/{n} ({pct:.0f}%)",
    }


def main():
    METRICS_DIR.mkdir(exist_ok=True)
    with open(METRICS_DIR / "sctm_A_vanilla.json") as f:
        A = json.load(f)
    with open(METRICS_DIR / "sctm_C_v3.json") as f:
        C = json.load(f)
    with open(METRICS_DIR / "sctm_D_retrieval.json") as f:
        D = json.load(f)
    # Prefer the new sctm_v4_20match.json (full-rollout rerun on the 20 v3-overlap ACCs)
    sctm_v4_new = METRICS_DIR / "sctm_v4_20match.json"
    sctm_v4_mid = METRICS_DIR / "sctm_v4_20.json"
    sctm_v4_old = METRICS_DIR / "sctm_v4.json"
    if sctm_v4_new.exists():
        sctm_v4_path = sctm_v4_new
    elif sctm_v4_mid.exists():
        sctm_v4_path = sctm_v4_mid
    else:
        sctm_v4_path = sctm_v4_old
    if sctm_v4_path.exists():
        V4 = json.load(open(sctm_v4_path))
    else:
        # Fall back: derive (pdb, L) from sanity_v4_20match dir contents.
        V4_dir_init = ROOT / "sanity_v4_20match"
        if not V4_dir_init.exists():
            V4_dir_init = ROOT / "sanity_v4_full20"
        if not V4_dir_init.exists():
            V4_dir_init = ROOT / "sanity_v4_clean"
        v4_entries = []
        for pdb_path in sorted(V4_dir_init.glob("*.pdb")):
            # Count distinct residue indices for first chain to compute L.
            seen = set()
            with open(pdb_path) as fh:
                for line in fh:
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        try:
                            seen.add(int(line[22:26]))
                        except ValueError:
                            pass
            if seen:
                # PDBs are concatenated copies of L residues, numbering 1..L repeats.
                L = max(seen)
                v4_entries.append({"pdb": pdb_path.name, "L": L})
        V4 = {"per_protein": v4_entries}
    with open(METRICS_DIR / "retrieval_top1_lddt.json") as f:
        retr = json.load(f)
    nb_to_val = {r["nb_acc"]: r["val_acc"] for r in retr}

    results = {"summary": {}, "per_protein": {"A_vanilla": [], "C_v3_ft": [], "V4_v4_ft": [], "D_retrieval": []}}

    # ----- Group A -----
    print("=== Group A_vanilla ===", flush=True)
    A_dir = ROOT / "sanity_vanilla_clean"; A_fb = ROOT / "sanity_vanilla"
    for i, entry in enumerate(A["per_protein"], 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_pdb_name(pdb_name)
        pred = A_dir / pdb_name
        if not pred.exists():
            pred = A_fb / pdb_name
        gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True); continue
        try:
            r = eval_AC_entry(pred, gt, L); r["acc"] = acc
            results["per_protein"]["A_vanilla"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)

    # ----- Group C -----
    print("=== Group C_v3_ft ===", flush=True)
    C_dir = ROOT / "sanity_v3_clean"
    for i, entry in enumerate(C["per_protein"], 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_pdb_name(pdb_name)
        pred = C_dir / pdb_name; gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}", flush=True); continue
        try:
            r = eval_AC_entry(pred, gt, L); r["acc"] = acc
            results["per_protein"]["C_v3_ft"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)

    # ----- Group V4 -----
    print("=== Group V4_v4_ft ===", flush=True)
    V4_dir = ROOT / "sanity_v4_20match"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_full20"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_clean"
    for i, entry in enumerate(V4.get("per_protein", []), 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_pdb_name(pdb_name)
        pred = V4_dir / pdb_name; gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True); continue
        try:
            r = eval_AC_entry(pred, gt, L); r["acc"] = acc
            results["per_protein"]["V4_v4_ft"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)

    # ----- Group D -----
    print("=== Group D_retrieval ===", flush=True)
    D_dir = ROOT / "retrieval_neighbors"
    for i, entry in enumerate(D["per_protein"], 1):
        nb_pdb = entry["pdb"]; nb_acc = nb_pdb.split(".")[0]
        val_acc = nb_to_val.get(nb_acc)
        if val_acc is None:
            print(f"  [{i}] skip {nb_acc}: no val_acc", flush=True); continue
        pred = D_dir / nb_pdb; gt = gt_path_for(val_acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {nb_acc}->{val_acc}", flush=True); continue
        try:
            r = eval_D_entry(pred, gt); r["nb_acc"] = nb_acc; r["val_acc"] = val_acc
            results["per_protein"]["D_retrieval"].append(r)
        except Exception as e:
            print(f"  [{i}] {nb_acc}->{val_acc} ERROR: {e}", flush=True)

    for k in ("A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval"):
        results["summary"][k] = summarize(results["per_protein"][k])

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT_PATH}\n")
    print("=== TM-score / GDT-TS four-group summary ===")
    print(f"{'Group':<13}{'n':>4}  {'TM(med)':>8}  {'TM(mean)':>9}  {'GDT(med)':>9}  {'GDT(mean)':>10}  {'Pass@TM>0.5':>12}")
    for grp in ("A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval"):
        s = results["summary"][grp]
        def f(x, fmt="6.3f"):
            return ("--" if x is None else format(x, fmt))
        print(f"{grp:<13}{s['n']:>4}  {f(s['tm_median']):>8}  {f(s['tm_mean']):>9}  {f(s['gdt_median']):>9}  {f(s['gdt_mean']):>10}  {s['pass_tm_0.5']:>12}")


if __name__ == "__main__":
    main()
