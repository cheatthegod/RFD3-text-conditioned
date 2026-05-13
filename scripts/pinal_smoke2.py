"""Smoke test v2: T2struc on GPU, SaProt on CPU (workaround for tight GPU memory).
Monkey-patches design_utils to keep SaProt on CPU and runs everything via host.
"""
import os
import sys
import time

PINAL_ROOT = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Denovo-Pinal"
os.environ["PINAL_MODEL_ROOT"] = os.path.join(PINAL_ROOT, "weights")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, PINAL_ROOT)
os.chdir(PINAL_ROOT)

import torch
print(f"[smoke2] Free: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")

# Patch: load SaProt to CPU instead of GPU
import utils.design_utils as du
_orig_load_SaProtT = du.load_SaProtT
def _patched_load_SaProtT(cfg, SaProt_name="SaProt-T"):
    from collections import OrderedDict
    from models import SaProtIFModel
    model = SaProtIFModel(cfg.model).to(torch.bfloat16)
    ckpt = torch.load(os.path.join(du.MODEL_ROOT, SaProt_name, "pytorch_model.bin"), map_location='cpu')
    ckpt_model = OrderedDict({k[len("module."):]: v for k, v in ckpt["state_dict"].items()})
    model.load_state_dict(ckpt_model, strict=False)
    print("[patch] SaProt-T kept on CPU")
    return model  # don't move to DEVICE
du.load_SaProtT = _patched_load_SaProtT

# Patch SaProtPrepareGenerationInputs to put inputs on CPU
_orig_prep = du.SaProtPrepareGenerationInputs
def _patched_prep(structures, desc, saprot_text_tokenizer, saprot_tokenizer):
    # Build inputs on CPU
    saprot_input = []
    for s in structures:
        saprot_input.append("#" + "#".join([i for i in s.split() if i.isalpha() or i == "#"]))
    inputs = saprot_tokenizer(saprot_input, return_tensors="pt", max_length=1024, truncation=True, padding="max_length")
    # CPU
    encodings = saprot_text_tokenizer(desc, padding="longest", truncation=True, max_length=512, return_tensors="pt")
    return {
        "mask_prot_ids": inputs["input_ids"],
        "prot_masks": inputs["attention_mask"],
        "text_ids": encodings["input_ids"],
        "text_masks": encodings["attention_mask"],
        "prot_ids": None,
    }
du.SaProtPrepareGenerationInputs = _patched_prep

t0 = time.time()
print("[smoke2] Loading Pinal...")
du.load_pinal()
print(f"[smoke2] Loaded in {time.time()-t0:.1f}s; GPU free: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")

t0 = time.time()
desc = "Ribonuclease Y. Endoribonuclease that initiates mRNA decay."
print(f"[smoke2] Designing 5 seqs ...")
res = du.PinalDesign(desc=desc, num=5)
print(f"[smoke2] Design done in {time.time()-t0:.1f}s; got {len(res)} sequences")
for i, s in enumerate(res[:3]):
    print(f"  seq{i}: len={len(s)}, head={s[:60]}")
