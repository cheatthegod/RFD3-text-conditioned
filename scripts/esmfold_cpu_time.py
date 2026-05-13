"""Time ESMFold CPU on a short sequence to gauge throughput."""
import os, time, torch
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["OMP_NUM_THREADS"] = "32"
torch.set_num_threads(32)

from transformers import EsmForProteinFolding, AutoTokenizer
print("[time] loading...")
t = time.time()
m = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', torch_dtype=torch.float32, low_cpu_mem_usage=True)
m = m.eval()
try:
    m.trunk.set_chunk_size(64)
except Exception:
    pass
tok = AutoTokenizer.from_pretrained('facebook/esmfold_v1')
print(f"[time] loaded in {time.time()-t:.1f}s")

# Patch compute_tm
import transformers.models.esm.openfold_utils.loss as _ofloss
_orig_ctm = _ofloss.compute_tm
def _safe(*a, **k):
    try: return _orig_ctm(*a, **k)
    except: return torch.tensor(0.0)
_ofloss.compute_tm = _safe
import transformers.models.esm.modeling_esmfold as _mf
_mf.compute_tm = _safe

# Test on a short seq (~120aa)
seq = "MADRKGPSSRRPVTLEDIYGPPENFLEIEVRNPRTHGIGRSMYTDYEICCRTNIPAFKLRTSCVRRRYSDFEGFRDKLERESTRVNIPPLPGKWVTTGRFDDDVIEERRQGLEKFLQIVAGHPLLQTGSKVL"
print(f"[time] test seq len={len(seq)}")
inputs = tok([seq], return_tensors='pt', add_special_tokens=False)
t = time.time()
with torch.no_grad():
    out = m(**inputs)
print(f"[time] fold took {time.time()-t:.1f}s for len {len(seq)}")
plddt = out.plddt[0,:,1].mean().item()
print(f"[time] plddt_mean={plddt:.2f}")
