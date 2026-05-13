#!/usr/bin/env python3
"""Compute TM-score and GDT-TS for EIGHT protein design groups.

Groups:
    A_vanilla, C_v3_ft, V4_v4_ft (diffusion -> sliced first L residues, AF GT)
    D_retrieval (gz neighbor pdb, GT = QUERY's AF struct)
    Pinal, ProDVa, CFP-Gen, DPLM (ESMFold pdbs named {ACC}.pdb, AF GT)

Output: metrics/tmscore_gdtts_eight_group.json
"""
from __future__ import annotations

import gzip
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
METRICS_DIR = ROOT / "metrics"
GT_DIR = ROOT / "gt_pdbs_full"
OUT_PATH = METRICS_DIR / "tmscore_gdtts_eight_group.json"

TMALIGN = "/home/ubuntu/.local/bin/TMalign"
TMSCORE = "/home/ubuntu/.local/bin/TMscore"

GROUPS_ORDER = [
    "A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval",
    "Pinal", "ProDVa", "CFP-Gen", "DPLM",
]

# 20 ACCs (shared by A/C/V4 and ESMFold groups)
TARGET_ACCS = [
    "A0M2K0", "A1A4L0", "A1BEI1", "A1BHJ1", "A1WXX0",
    "A2BTM6", "A2BU00", "A2SR44", "A3PGM1", "A4FW56",
    "A4X4W1", "A5F2Y7", "A5FPF7", "A6TD85", "A6VM61",
    "A6ZPY9", "A7IAU7", "A7IC03", "A8Z668", "B0G143",
]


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


def eval_diffusion_entry(pred_path: Path, gt_path: Path, L_pred: int) -> dict:
    """For A/C/V4 -- slice diffusion output to first L residues, align to AF GT."""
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
    """For retrieval: pred is gz neighbor PDB, gt is gz AF query struct."""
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


def eval_esmfold_entry(pred_path: Path, gt_path: Path) -> dict:
    """For Pinal/ProDVa/CFP-Gen/DPLM: pred is plain ESMFold pdb, gt is gz AF."""
    with tempfile.TemporaryDirectory() as td:
        gt_unz = Path(td) / "gt.pdb"
        decompress_gz(gt_path, gt_unz)
        proc = run([TMALIGN, str(pred_path), str(gt_unz)])
        info = parse_tmalign_output(proc.stdout)
        gdt = None
        if info["L1"] == info["L2"]:
            proc2 = run([TMSCORE, str(pred_path), str(gt_unz)])
            gdt = parse_tmscore_gdt(proc2.stdout)
        if gdt is None:
            gdt = gdt_via_tmalign_rotation(pred_path, gt_unz)
        return {
            "tm_score": info["tm2"], "gdt_ts": gdt, "rmsd": info["rmsd"],
            "aligned_len": info["aligned_len"], "seq_id": info["seq_id"],
            "L_pred": info["L1"], "L_gt": info["L2"],
        }


def compute_mean_plddt(pdb_path: Path) -> Optional[float]:
    """Mean of B-factor on CA atoms. Pinal seems to use 0-1; ESMFold typically 0-100.
    We auto-detect: if max <= 1.0, multiply by 100."""
    vals = []
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    b = float(line[60:66])
                    vals.append(b)
                except ValueError:
                    pass
    if not vals:
        return None
    mx = max(vals)
    if mx <= 1.0:
        return 100.0 * sum(vals) / len(vals)
    return sum(vals) / len(vals)


def acc_from_diffusion_name(name: str) -> str:
    m = re.match(r"___afdb_plddt____([A-Z0-9]+)__1_____\.pdb$", name)
    return m.group(1) if m else name


def gt_path_for(acc: str) -> Path:
    return GT_DIR / f"AF-{acc}-F1-model_v6.pdb.gz"


def count_residues(pdb_path: Path) -> int:
    seen = set()
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    seen.add(int(line[22:26]))
                except ValueError:
                    pass
    return max(seen) if seen else 0


def summarize(rows: list[dict]) -> dict:
    tms = [r["tm_score"] for r in rows if r.get("tm_score") is not None]
    gdts = [r["gdt_ts"] for r in rows if r.get("gdt_ts") is not None]
    plddts = [r["plddt_mean"] for r in rows if r.get("plddt_mean") is not None]
    pass_tm = sum(1 for v in tms if v > 0.5); n = len(rows)
    pct = (100.0 * pass_tm / n) if n else 0.0
    return {
        "n": n,
        "tm_median": statistics.median(tms) if tms else None,
        "tm_mean": statistics.mean(tms) if tms else None,
        "gdt_median": statistics.median(gdts) if gdts else None,
        "gdt_mean": statistics.mean(gdts) if gdts else None,
        "pass_tm_0.5": f"{pass_tm}/{n} ({pct:.0f}%)",
        "plddt_mean": (statistics.mean(plddts) if plddts else None),
    }


def main():
    t0 = time.time()
    last_print = t0
    METRICS_DIR.mkdir(exist_ok=True)

    # --- Build queries for each group ---
    print("=== Loading scTM JSONs ===", flush=True)
    with open(METRICS_DIR / "sctm_A_vanilla.json") as f:
        A = json.load(f)
    with open(METRICS_DIR / "sctm_C_v3.json") as f:
        C = json.load(f)
    with open(METRICS_DIR / "sctm_D_retrieval.json") as f:
        D = json.load(f)
    with open(METRICS_DIR / "retrieval_top1_lddt.json") as f:
        retr = json.load(f)
    nb_to_val = {r["nb_acc"]: r["val_acc"] for r in retr}

    results = {"summary": {}, "per_protein": {g: [] for g in GROUPS_ORDER}}

    def maybe_progress(tag, i, n):
        nonlocal last_print
        now = time.time()
        if now - last_print >= 300 or i == n:
            elapsed = now - t0
            print(f"  [progress] tag={tag} done {i}/{n}, total elapsed {elapsed/60:.1f} min", flush=True)
            last_print = now

    # ----- Group A_vanilla -----
    print("\n=== Group A_vanilla ===", flush=True)
    A_dir = ROOT / "sanity_vanilla_clean"; A_fb = ROOT / "sanity_vanilla"
    A_entries = A["per_protein"]
    for i, entry in enumerate(A_entries, 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_diffusion_name(pdb_name)
        pred = A_dir / pdb_name
        if not pred.exists():
            pred = A_fb / pdb_name
        gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True); continue
        try:
            r = eval_diffusion_entry(pred, gt, L); r["acc"] = acc
            r["plddt_mean"] = None  # diffusion outputs have B-factor=0
            results["per_protein"]["A_vanilla"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)
        maybe_progress("A_vanilla", i, len(A_entries))

    # ----- Group C_v3_ft -----
    print("\n=== Group C_v3_ft ===", flush=True)
    C_dir = ROOT / "sanity_v3_clean"
    for i, entry in enumerate(C["per_protein"], 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_diffusion_name(pdb_name)
        pred = C_dir / pdb_name; gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}", flush=True); continue
        try:
            r = eval_diffusion_entry(pred, gt, L); r["acc"] = acc
            r["plddt_mean"] = None
            results["per_protein"]["C_v3_ft"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)
        maybe_progress("C_v3_ft", i, len(C["per_protein"]))

    # ----- Group V4_v4_ft -----
    print("\n=== Group V4_v4_ft ===", flush=True)
    V4_dir = ROOT / "sanity_v4_20match"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_full20"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_clean"
    # Build entries by listing dir
    v4_entries = []
    for pdb_path in sorted(V4_dir.glob("___afdb_plddt____*.pdb")):
        L = count_residues(pdb_path)
        if L:
            v4_entries.append({"pdb": pdb_path.name, "L": L})
    print(f"  V4 dir: {V4_dir}, n={len(v4_entries)}", flush=True)
    for i, entry in enumerate(v4_entries, 1):
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_diffusion_name(pdb_name)
        pred = V4_dir / pdb_name; gt = gt_path_for(acc)
        if not pred.exists() or not gt.exists():
            print(f"  [{i}] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True); continue
        try:
            r = eval_diffusion_entry(pred, gt, L); r["acc"] = acc
            r["plddt_mean"] = None
            results["per_protein"]["V4_v4_ft"].append(r)
        except Exception as e:
            print(f"  [{i}] {acc} ERROR: {e}", flush=True)
        maybe_progress("V4_v4_ft", i, len(v4_entries))

    # ----- Group D_retrieval -----
    print("\n=== Group D_retrieval ===", flush=True)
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
            r["plddt_mean"] = None
            results["per_protein"]["D_retrieval"].append(r)
        except Exception as e:
            print(f"  [{i}] {nb_acc}->{val_acc} ERROR: {e}", flush=True)
        maybe_progress("D_retrieval", i, len(D["per_protein"]))

    # ----- ESMFold-folded groups -----
    esmfold_groups = {
        "Pinal":   ROOT / "sanity_pinal_clean",
        "ProDVa":  ROOT / "sanity_prodva_clean",
        "CFP-Gen": ROOT / "sanity_cfpgen_clean",
        "DPLM":    ROOT / "sanity_dplm_clean",
    }
    for grp_name, grp_dir in esmfold_groups.items():
        print(f"\n=== Group {grp_name} ({grp_dir.name}) ===", flush=True)
        for i, acc in enumerate(TARGET_ACCS, 1):
            pred = grp_dir / f"{acc}.pdb"
            gt = gt_path_for(acc)
            if not pred.exists() or not gt.exists():
                print(f"  [{i}] skip {acc}: pred={pred.exists()} gt={gt.exists()}", flush=True); continue
            try:
                r = eval_esmfold_entry(pred, gt); r["acc"] = acc
                r["plddt_mean"] = compute_mean_plddt(pred)
                results["per_protein"][grp_name].append(r)
            except Exception as e:
                print(f"  [{i}] {acc} ERROR: {e}", flush=True)
            maybe_progress(grp_name, i, len(TARGET_ACCS))

    # ----- Summarize and write -----
    for k in GROUPS_ORDER:
        results["summary"][k] = summarize(results["per_protein"][k])

    OUT_PATH.write_text(json.dumps(results, indent=2))
    elapsed = time.time() - t0
    print(f"\nWrote {OUT_PATH}  (elapsed {elapsed/60:.1f} min)\n", flush=True)
    print("=== TM-score / GDT-TS eight-group summary ===")
    print(f"{'Group':<13}{'n':>4}  {'TM(med)':>8}  {'GDT(med)':>9}  {'Pass@TM>0.5':>12}  {'pLDDT':>7}")
    for grp in GROUPS_ORDER:
        s = results["summary"][grp]
        def f(x, fmt="6.3f"):
            return ("--" if x is None else format(x, fmt))
        plddt = ("--" if s.get("plddt_mean") is None else format(s["plddt_mean"], "5.1f"))
        print(f"{grp:<13}{s['n']:>4}  {f(s['tm_median']):>8}  {f(s['gdt_median']):>9}  {s['pass_tm_0.5']:>12}  {plddt:>7}")


if __name__ == "__main__":
    main()
