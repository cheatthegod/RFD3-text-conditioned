"""Smoke test: load Pinal 1.2B + SaProt-T and design one protein."""
import os
import sys
import time

# Set model root absolute
PINAL_ROOT = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Denovo-Pinal"
os.environ["PINAL_MODEL_ROOT"] = os.path.join(PINAL_ROOT, "weights")
# Pick least-used GPU (we have 4.4GB free on each)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, PINAL_ROOT)
os.chdir(PINAL_ROOT)

import torch
print(f"[smoke] CUDA available: {torch.cuda.is_available()}")
print(f"[smoke] Device: {torch.cuda.get_device_name(0)}")
free, total = torch.cuda.mem_get_info()
print(f"[smoke] Free/total: {free/1e9:.2f} / {total/1e9:.2f} GB")

from utils.design_utils import load_pinal, PinalDesign

t0 = time.time()
print("[smoke] Loading Pinal...")
load_pinal()
print(f"[smoke] Loaded in {time.time()-t0:.1f}s")
free, total = torch.cuda.mem_get_info()
print(f"[smoke] Free after load: {free/1e9:.2f} GB")

t0 = time.time()
desc = "Ribonuclease Y. Endoribonuclease that initiates mRNA decay."
print(f"[smoke] Designing 5 seqs for: {desc[:60]!r} ...")
res = PinalDesign(desc=desc, num=5)
print(f"[smoke] Design done in {time.time()-t0:.1f}s; got {len(res)} sequences")
for i, s in enumerate(res[:3]):
    print(f"  seq{i}: len={len(s)}, head={s[:40]}...")
