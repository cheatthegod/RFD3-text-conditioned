"""ESMFold the 20 Pinal-generated sequences and save PDBs + pLDDT.

Strategy (mirroring cfpgen pattern): split ESMFold across GPU and CPU.
ESM-3B backbone (10.5 GB fp32) -> CPU; trunk+heads (~2.6 GB) -> GPU.
This works with only ~4.4 GB free on shared H100s.

Skip ACCs that already have a valid PDB (resume support).
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

OUT_PDB_DIR = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_pinal_clean"
FASTA_IN = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/proteins_pinal.fasta"
LOG_PATH = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/metrics/pinal_inference_log.json"

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["OMP_NUM_THREADS"] = "32"
torch.set_num_threads(32)

os.makedirs(OUT_PDB_DIR, exist_ok=True)

# Parse fasta
records = []
with open(FASTA_IN) as f:
    cur_acc = None
    cur_seq = []
    for line in f:
        line = line.rstrip()
        if line.startswith(">"):
            if cur_acc:
                records.append((cur_acc, "".join(cur_seq)))
            cur_acc = line[1:].split()[0]
            cur_seq = []
        else:
            cur_seq.append(line)
    if cur_acc:
        records.append((cur_acc, "".join(cur_seq)))
print(f"[esmfold] Loaded {len(records)} sequences", flush=True)

VALID = set("ACDEFGHIKLMNPQRSTVWY")
clean_records = []
for acc, s in records:
    cleaned = "".join(c for c in s if c in VALID)
    clean_records.append((acc, cleaned))
records = clean_records

# Check existing PDBs (resume mode)
existing = set()
for acc, _ in records:
    pdb_path = os.path.join(OUT_PDB_DIR, f"{acc}.pdb")
    if os.path.exists(pdb_path) and os.path.getsize(pdb_path) > 1000:
        existing.add(acc)
print(f"[esmfold] {len(existing)} ACCs already have PDBs, skipping", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
free_gb = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0
print(f"[esmfold] device={device}, GPU free={free_gb:.2f} GB", flush=True)

print(f"[esmfold] loading ESMFold v1 with device_map split ...", flush=True)
from transformers import EsmForProteinFolding, AutoTokenizer

if device == "cuda":
    # Put small portion on GPU (3.5 GB headroom for activations on tight-memory GPU)
    gpu_budget_gb = max(0.3, free_gb - 3.5)
    max_mem = {0: f"{gpu_budget_gb:.1f}GiB", "cpu": "80GiB"}
    print(f"[esmfold] max_memory={max_mem}", flush=True)
    esmfold = EsmForProteinFolding.from_pretrained(
        "facebook/esmfold_v1",
        torch_dtype=torch.float32,
        device_map="auto",
        max_memory=max_mem,
        low_cpu_mem_usage=True,
    )
else:
    esmfold = EsmForProteinFolding.from_pretrained(
        "facebook/esmfold_v1",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

esmfold = esmfold.eval()
if hasattr(esmfold, "hf_device_map"):
    gpu_layers = sum(1 for v in esmfold.hf_device_map.values() if v != "cpu" and v != "disk")
    cpu_layers = sum(1 for v in esmfold.hf_device_map.values() if v == "cpu")
    print(f"[esmfold] hf_device_map: {gpu_layers} on GPU, {cpu_layers} on CPU", flush=True)

tokenizer = AutoTokenizer.from_pretrained('facebook/esmfold_v1')

# Patch compute_tm (degenerate-distogram crash)
import transformers.models.esm.openfold_utils.loss as _ofloss
_orig_ctm = _ofloss.compute_tm
def _safe_ctm(*a, **k):
    try:
        return _orig_ctm(*a, **k)
    except Exception:
        return torch.tensor(0.0, device=a[0].device if len(a) else (f"cuda:0" if device == "cuda" else "cpu"))
_ofloss.compute_tm = _safe_ctm
import transformers.models.esm.modeling_esmfold as _modef
_modef.compute_tm = _safe_ctm

# Default chunk
try:
    esmfold.trunk.set_chunk_size(64)
    print("[esmfold] trunk chunk_size=64", flush=True)
except Exception:
    pass

free_after = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0
print(f"[esmfold] loaded; GPU free {free_after:.2f} GB", flush=True)

# Load existing log to update
if os.path.exists(LOG_PATH):
    with open(LOG_PATH) as f:
        log = json.load(f)
else:
    log = {}

t_total = time.time()
done_count = 0
chunk_sizes = [64, 32, 16, 8, 4]
for i, (acc, seq) in enumerate(records):
    if not seq:
        print(f"[esmfold] [{i+1:>2}/{len(records)}] {acc}: empty seq, skip", flush=True)
        continue
    if acc in existing:
        print(f"[esmfold] [{i+1:>2}/{len(records)}] {acc}: PDB exists, skip", flush=True)
        # Still ensure log has entries
        if acc in log and log[acc].get("pdb_path") is None:
            log[acc]["pdb_path"] = os.path.join(OUT_PDB_DIR, f"{acc}.pdb")
        continue

    L = len(seq)
    pdb_path = os.path.join(OUT_PDB_DIR, f"{acc}.pdb")

    folded = False
    for try_chunk in chunk_sizes:
        try:
            esmfold.trunk.set_chunk_size(try_chunk)
            t0 = time.time()
            inputs = tokenizer([seq], return_tensors='pt', add_special_tokens=False)
            # Inputs go to GPU first; with hf device_map they'll be migrated as needed
            inputs = {k: (v.to("cuda") if device == "cuda" else v) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = esmfold(**inputs)
            plddt = outputs.plddt[0]  # (L, atoms)
            plddt_ca = plddt[:, 1].cpu().numpy()
            plddt_mean = float(plddt_ca.mean())
            if plddt_mean <= 1.0:
                plddt_mean *= 100.0
            pdb_str = esmfold.output_to_pdb(outputs)[0]
            with open(pdb_path, "w") as f:
                f.write(pdb_str)
            dt = time.time() - t0
            print(f"[esmfold] [{i+1:>2}/{len(records)}] {acc}: L={L} chunk={try_chunk} pLDDT={plddt_mean:.1f} t={dt:.1f}s", flush=True)
            if acc in log:
                log[acc]["plddt_mean"] = round(plddt_mean, 2)
                log[acc]["pdb_path"] = pdb_path
                log[acc]["fold_time_s"] = round(dt, 2)
                log[acc]["seq_len_folded"] = L
                log[acc]["esmfold_chunk_size"] = try_chunk
            del outputs, inputs, plddt
            torch.cuda.empty_cache() if device == "cuda" else None
            folded = True
            done_count += 1
            break
        except torch.cuda.OutOfMemoryError:
            print(f"[esmfold] [{i+1:>2}/{len(records)}] {acc}: L={L} chunk={try_chunk} OOM, retrying smaller", flush=True)
            torch.cuda.empty_cache() if device == "cuda" else None
        except Exception as e:
            print(f"[esmfold] [{i+1:>2}/{len(records)}] {acc}: ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache() if device == "cuda" else None
            break
    if not folded:
        if acc in log:
            log[acc]["plddt_mean"] = None
            log[acc]["pdb_path"] = None
            log[acc]["fold_error"] = "all chunk sizes failed"

# Save log
with open(LOG_PATH, "w") as f:
    json.dump(log, f, indent=2)
print(f"[esmfold] Total time {time.time()-t_total:.1f}s; new folds = {done_count}", flush=True)

ok = sum(1 for v in log.values() if v.get("plddt_mean") is not None)
print(f"[esmfold] DONE: {ok}/{len(log)} folds successful", flush=True)
print(f"[esmfold] PDB dir: {OUT_PDB_DIR}", flush=True)
