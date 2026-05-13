"""Run Pinal 1.2B on the 20-ACC benchmark and save generated sequences.

T2struc on GPU, SaProt on CPU (tight GPU memory: H100s are root-owned by vLLM, ~4.4GB free).
Outputs:
  - proteins_pinal.fasta  : best (first / highest-logp) seq per ACC
  - pinal_inference_log.json : full record per ACC
"""
import os
import sys
import time
import json

PINAL_ROOT = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Denovo-Pinal"
os.environ["PINAL_MODEL_ROOT"] = os.path.join(PINAL_ROOT, "weights")
# GPU 2 has ~4.4GB free, no other ubuntu user contender (vLLM only)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
sys.path.insert(0, PINAL_ROOT)
os.chdir(PINAL_ROOT)

OUT_DIR = "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design"
TEXTS_JSON = f"{OUT_DIR}/metrics/test_set_texts.json"
FASTA_OUT = f"{OUT_DIR}/proteins_pinal.fasta"
LOG_OUT = f"{OUT_DIR}/metrics/pinal_inference_log.json"

import torch
from collections import OrderedDict
import utils.design_utils as du
from models import SaProtIFModel

# --- Patch: load SaProt-T to CPU ---
def _patched_load_SaProtT(cfg, SaProt_name="SaProt-T"):
    model = SaProtIFModel(cfg.model).to(torch.bfloat16)
    ckpt = torch.load(os.path.join(du.MODEL_ROOT, SaProt_name, "pytorch_model.bin"), map_location='cpu')
    ckpt_model = OrderedDict({k[len("module."):]: v for k, v in ckpt["state_dict"].items()})
    model.load_state_dict(ckpt_model, strict=False)
    return model  # stay on CPU
du.load_SaProtT = _patched_load_SaProtT

# Patch SaProtPrepareGenerationInputs to keep tensors on CPU (SaProt is on CPU)
def _patched_prep(structures, desc, saprot_text_tokenizer, saprot_tokenizer):
    saprot_input = []
    for s in structures:
        saprot_input.append("#" + "#".join([i for i in s.split() if i.isalpha() or i == "#"]))
    inputs = saprot_tokenizer(saprot_input, return_tensors="pt", max_length=1024, truncation=True, padding="max_length")
    encodings = saprot_text_tokenizer(desc, padding="longest", truncation=True, max_length=512, return_tensors="pt")
    return {
        "mask_prot_ids": inputs["input_ids"],
        "prot_masks": inputs["attention_mask"],
        "text_ids": encodings["input_ids"],
        "text_masks": encodings["attention_mask"],
        "prot_ids": None,
    }
du.SaProtPrepareGenerationInputs = _patched_prep

# Patch T2StrucDefaultGenerationConfig to reduce max_length (save activation memory)
from transformers import GenerationConfig
def _patched_t2struc_cfg():
    return GenerationConfig(
        temperature=1,
        top_k=40,
        top_p=1,
        do_sample=True,
        num_beams=1,
        repetition_penalty=1.0,
        max_length=384,   # was 1024; cuts T2struc activations ~3x
        min_length=64,
    )
du.T2StrcuDefaultGenerationConfig = _patched_t2struc_cfg

# Patch T2StrucGeneration to return fewer sequences per batch (lower bs to save activation memory)
N_RETURN = 2  # was 5
def _patched_t2struc_gen(t2struc, T2StrucGenerationDict, T2StrucGenerationConfig, structre_tokenizer):
    sample_results = t2struc.plm.generate(
        do_sample=True,
        generation_config=T2StrucGenerationConfig,
        num_return_sequences=N_RETURN,
        return_dict_in_generate=True,
        **T2StrucGenerationDict,
    )
    return {
        "structure": structre_tokenizer.batch_decode(du.TO_LIST(sample_results.sequences)),
        "structrue_logp": torch.sum(sample_results.log_p, dim=-1).cpu().numpy().tolist(),
    }
du.T2StrucGeneration = _patched_t2struc_gen


def main():
    print(f"[pinal] Loading text inputs from {TEXTS_JSON}")
    with open(TEXTS_JSON) as f:
        td = json.load(f)
    texts = td["texts"]
    accs = list(texts.keys())
    print(f"[pinal] {len(accs)} ACCs to process")

    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    print(f"[pinal] GPU free before load: {free_gb:.2f} GB")

    t_load = time.time()
    print("[pinal] Loading models ...")
    du.load_pinal()
    print(f"[pinal] Models loaded in {time.time()-t_load:.1f}s; GPU free: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")

    log = {}
    fasta_records = []
    t0 = time.time()
    last_progress = t0
    n_designs = 3  # candidates per ACC (N_RETURN above caps actual returned per loop)

    for i, acc in enumerate(accs):
        entry = texts[acc]
        desc = entry["text"]
        # Truncate desc if extreme
        if len(desc) > 1500:
            desc = desc[:1500]
        try:
            torch.cuda.empty_cache()
            t1 = time.time()
            res = du.PinalDesign(desc=desc, num=n_designs)
            dt = time.time() - t1
            # res is list of sequences sorted by normalized logp (best first)
            best_seq = res[0] if res else ""
            log[acc] = {
                "text_input": desc,
                "generated_seq": best_seq,
                "seq_len": len(best_seq),
                "n_candidates": len(res),
                "all_candidates": res[:5],
                "design_time_s": round(dt, 2),
                # pLDDT will be filled by ESMFold stage
                "plddt_mean": None,
                "pdb_path": None,
            }
            fasta_records.append((acc, best_seq, desc[:80]))
            print(f"[pinal] [{i+1:>2}/{len(accs)}] {acc}: len={len(best_seq):>4} ({dt:.1f}s) {desc[:50]!r}")
        except Exception as e:
            print(f"[pinal] [{i+1:>2}/{len(accs)}] {acc}: ERROR {type(e).__name__}: {e}")
            log[acc] = {"text_input": desc, "generated_seq": "", "error": f"{type(e).__name__}: {e}"}

        # 10-min progress
        if time.time() - last_progress > 600:
            print(f"[pinal] PROGRESS: {i+1}/{len(accs)} done, elapsed {time.time()-t0:.0f}s")
            last_progress = time.time()

    print(f"[pinal] All done in {time.time()-t0:.1f}s")

    # Save fasta
    os.makedirs(os.path.dirname(FASTA_OUT), exist_ok=True)
    with open(FASTA_OUT, "w") as f:
        for acc, seq, desc in fasta_records:
            if seq:
                f.write(f">{acc} | {desc}\n{seq}\n")
    print(f"[pinal] Wrote {len([1 for _,s,_ in fasta_records if s])} seqs to {FASTA_OUT}")

    # Save log (partial; pLDDT/PDB filled by ESMFold stage)
    os.makedirs(os.path.dirname(LOG_OUT), exist_ok=True)
    with open(LOG_OUT, "w") as f:
        json.dump(log, f, indent=2)
    print(f"[pinal] Wrote inference log to {LOG_OUT}")


if __name__ == "__main__":
    main()
