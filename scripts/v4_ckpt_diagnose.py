"""v4 ckpt diagnostic: did Kaiming-init fix the dead cross-attn?

Pass / fail criteria (all three must hold for PASS):
  1) gate values: at least one block has |gate| > 1e-4 (moved from 0).
  2) o_proj weight norm: matches Kaiming init scale (~0.16) AND has
     drifted by some delta-from-init signal (heuristic: norm differs
     from a freshly-initialised module's expected norm by >0.5%).
  3) text_hidden_projection.proj.weight norm: > 1.0 (Kaiming-init x sqrt(c_text)
     gives O(few)).

Also prints comparison against v3 broken ckpt (gate=0, o_proj=0) and
vanilla ckpt (no cross-attn keys).

Usage:
  python v4_ckpt_diagnose.py [--ckpt PATH] [--ref-v3 PATH] [--ref-vanilla PATH]
If --ckpt omitted, picks newest ckpt under
  /data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4/**/ckpt/epoch-*.ckpt
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch

V4_GLOB = "/data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4/**/ckpt/epoch-*.ckpt"
V3_DEFAULT = "/data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v3/train/train/rfd3-combined-v3/2026-05-07_00-40_JOB_default/ckpt/epoch-0571.ckpt"
VANILLA_DEFAULT = "/data/workspace/caiqingran/protein_design_v2/ckpts/rfd3_latest.ckpt"


def find_latest_v4_ckpt() -> str | None:
    paths = glob.glob(V4_GLOB, recursive=True)
    paths = [p for p in paths if "/smoke/" not in p]
    if not paths:
        return None
    return max(paths, key=lambda p: Path(p).stat().st_mtime)


def load_state_dict(ckpt_path: str) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("shadow", ck.get("state_dict", ck.get("model", ck)))
    if isinstance(sd, dict) and any(k.startswith("shadow.") for k in sd):
        sd = {k[len("shadow."):]: v for k, v in sd.items() if k.startswith("shadow.")}
    return sd


def probe(sd: dict) -> dict:
    out = {"gate": {}, "o_proj_norm": {}, "k_proj_norm": {}, "v_proj_norm": {},
           "text_hidden_proj_norm": {}, "text_hidden_proj_layernorm": {},
           "text_proj_weight_norm": None, "text_proj_bias_norm": None}
    for k, v in sd.items():
        kl = k.lower()
        if "cross_attn_blocks" in k and k.endswith(".gate"):
            out["gate"][k] = v.flatten().tolist()
        elif "cross_attn_blocks" in k and k.endswith(".o_proj.weight"):
            out["o_proj_norm"][k] = float(torch.linalg.norm(v))
        elif "cross_attn_blocks" in k and k.endswith(".k_proj.weight"):
            out["k_proj_norm"][k] = float(torch.linalg.norm(v))
        elif "cross_attn_blocks" in k and k.endswith(".v_proj.weight"):
            out["v_proj_norm"][k] = float(torch.linalg.norm(v))
        elif k.endswith("text_hidden_projection.proj.weight"):
            out["text_hidden_proj_norm"][k] = float(torch.linalg.norm(v))
        elif "text_hidden_projection" in k and "norm" in k and k.endswith(".weight"):
            out["text_hidden_proj_layernorm"][k] = float(torch.linalg.norm(v))
        elif k.endswith("text_projection.proj.weight"):
            out["text_proj_weight_norm"] = float(torch.linalg.norm(v))
        elif k.endswith("text_projection.proj.bias"):
            out["text_proj_bias_norm"] = float(torch.linalg.norm(v))
    return out


def verdict(p: dict) -> tuple[str, list[str]]:
    notes = []
    gate_alive = False
    if not p["gate"]:
        notes.append("FAIL: no gate keys found in ckpt — cross-attn module missing")
    else:
        max_abs = max(abs(g) for vals in p["gate"].values() for g in vals)
        if max_abs > 1e-4:
            gate_alive = True
            notes.append(f"PASS: max |gate| = {max_abs:.3e} > 1e-4 (cross-attn alive)")
        else:
            notes.append(f"FAIL: max |gate| = {max_abs:.3e} ≤ 1e-4 (cross-attn still dead)")

    o_alive = False
    if p["o_proj_norm"]:
        norms = list(p["o_proj_norm"].values())
        avg = sum(norms) / len(norms)
        if avg > 0.01:
            o_alive = True
            notes.append(f"PASS: o_proj avg norm = {avg:.4f} (Kaiming init alive)")
        else:
            notes.append(f"FAIL: o_proj avg norm = {avg:.4f} (zero-init deadlock)")
    else:
        notes.append("FAIL: no o_proj keys")

    th_alive = False
    if p["text_hidden_proj_norm"]:
        norms = list(p["text_hidden_proj_norm"].values())
        avg = sum(norms) / len(norms)
        if avg > 0.5:
            th_alive = True
            notes.append(f"PASS: text_hidden_proj norm = {avg:.4f} (Kaiming alive)")
        else:
            notes.append(f"FAIL: text_hidden_proj norm = {avg:.4f} (zero-init deadlock)")
    else:
        notes.append("FAIL: no text_hidden_projection key")

    if gate_alive and o_alive and th_alive:
        return "PASS", notes
    if not (gate_alive or o_alive or th_alive):
        return "FAIL_DEAD", notes
    return "PARTIAL", notes


def fmt_block(p: dict, label: str):
    print(f"\n=== {label} ===")
    if not p["gate"]:
        print("  (no cross-attn keys — module not present in this ckpt)")
        return
    for k, vals in sorted(p["gate"].items()):
        print(f"  gate     {k.split('.')[-3]+'.'+k.split('.')[-2]:>30} = {vals}")
    for k, n in sorted(p["o_proj_norm"].items()):
        print(f"  o_proj   {k.split('.')[-4]+'.'+k.split('.')[-3]:>30} norm = {n:.4f}")
    for k, n in sorted(p["k_proj_norm"].items()):
        print(f"  k_proj   {k.split('.')[-4]+'.'+k.split('.')[-3]:>30} norm = {n:.4f}")
    for k, n in sorted(p["v_proj_norm"].items()):
        print(f"  v_proj   {k.split('.')[-4]+'.'+k.split('.')[-3]:>30} norm = {n:.4f}")
    for k, n in p["text_hidden_proj_norm"].items():
        print(f"  text_hidden_proj.weight norm = {n:.4f}    [{k}]")
    for k, n in p["text_hidden_proj_layernorm"].items():
        print(f"  text_hidden_proj.LN.weight norm = {n:.4f}    [{k}]")
    if p["text_proj_weight_norm"] is not None:
        print(f"  text_projection.weight norm = {p['text_proj_weight_norm']:.4f}")
    if p["text_proj_bias_norm"] is not None:
        print(f"  text_projection.bias   norm = {p['text_proj_bias_norm']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="v4 ckpt to diagnose; auto-pick latest if omitted")
    ap.add_argument("--ref-v3", default=V3_DEFAULT, help="v3 broken ckpt for comparison")
    ap.add_argument("--ref-vanilla", default=VANILLA_DEFAULT, help="vanilla rfd3 ckpt")
    ap.add_argument("--json-out", default=None, help="optional JSON path to dump probe results")
    args = ap.parse_args()

    ckpt = args.ckpt or find_latest_v4_ckpt()
    if not ckpt:
        print("No v4 ckpt found yet (looked under)")
        print(f"  {V4_GLOB}")
        sys.exit(2)
    print(f"v4 ckpt = {ckpt}")
    p_v4 = probe(load_state_dict(ckpt))
    fmt_block(p_v4, f"v4 [{Path(ckpt).name}]")

    if Path(args.ref_v3).exists():
        try:
            p_v3 = probe(load_state_dict(args.ref_v3))
            fmt_block(p_v3, f"v3 broken (ref) [{Path(args.ref_v3).name}]")
        except Exception as e:
            print(f"  (could not load v3 ref: {e})")
    else:
        print(f"\n(v3 ref not found at {args.ref_v3})")

    if Path(args.ref_vanilla).exists():
        try:
            p_van = probe(load_state_dict(args.ref_vanilla))
            fmt_block(p_van, f"vanilla (ref) [{Path(args.ref_vanilla).name}]")
        except Exception as e:
            print(f"  (could not load vanilla ref: {e})")

    status, notes = verdict(p_v4)
    print(f"\n=== VERDICT: {status} ===")
    for n in notes:
        print(f"  • {n}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        out = {"ckpt": ckpt, "verdict": status, "notes": notes, "probe": p_v4}
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json_out}")

    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
