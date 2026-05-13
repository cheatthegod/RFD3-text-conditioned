#!/usr/bin/env python3
"""ESMFold the ProDVa-generated sequences and write 1 PDB per ACC.

Reads the FASTA produced by run_prodva_inference.py, folds each sequence,
writes {ACC}.pdb files and updates the inference log with pLDDT / pdb_path.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,max_split_size_mb:128')
import sys
import json
import time
import argparse
import gc
from pathlib import Path


AA_3LETTER = {
    'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
    'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
    'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
    'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR',
}


def read_fasta(path):
    items = []
    with open(path) as f:
        cur = None
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('>'):
                if cur is not None:
                    items.append(cur)
                cur = {'name': line[1:].strip(), 'seq': ''}
            elif cur is not None:
                cur['seq'] += line.strip()
        if cur is not None:
            items.append(cur)
    return items


def write_pdb_from_esmfold(esmfold, output_dict, sequence, path):
    """Use ESMFold's output_to_pdb helper for proper atom37 layout."""
    pdb_strs = esmfold.output_to_pdb(output_dict)
    pdb_str = pdb_strs[0]
    with open(path, 'w') as f:
        f.write(pdb_str)
    # pLDDT extraction: per-residue pLDDT mean
    import numpy as np
    plddt = output_dict['plddt'].cpu().float().numpy()  # (B, L, atom37) or (B, L)
    if plddt.ndim == 3:
        # plddt is per-atom; use mean
        plddt_res = plddt[0].mean(axis=-1)
    else:
        plddt_res = plddt[0]
    return float(plddt_res.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fasta',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_prodva_clean/proteins_prodva.fasta')
    ap.add_argument('--out_dir',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_prodva_clean')
    ap.add_argument('--log_path',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/metrics/prodva_inference_log.json')
    ap.add_argument('--dtype', default='float16', choices=['float32', 'float16', 'bfloat16'])
    ap.add_argument('--chunk_size', type=int, default=32)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--load_in_4bit', action='store_true', help='Load ESMFold backbone in 4-bit (saves ~3.5x memory)')
    ap.add_argument('--max_seq_len', type=int, default=400, help='Truncate sequences to this length to fit GPU memory')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = read_fasta(args.fasta)
    print(f'Loaded {len(items)} sequences from {args.fasta}')

    import torch
    import numpy as np
    dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]

    print('Loading ESMFold v1...')
    t0 = time.time()
    from transformers import EsmForProteinFolding, AutoTokenizer

    # Patch compute_tm to avoid degenerate-distogram crash
    import transformers.models.esm.openfold_utils.loss as _ofloss
    import transformers.models.esm.modeling_esmfold as _modef
    _orig_ctm = _ofloss.compute_tm
    def _safe_ctm(*a, **k):
        try:
            return _orig_ctm(*a, **k)
        except Exception:
            return torch.tensor(0.0, device=a[0].device if len(a) else 'cuda')
    _ofloss.compute_tm = _safe_ctm
    _modef.compute_tm = _safe_ctm

    # Choose GPU with most free memory
    if args.device == 'auto':
        free_per_gpu = []
        for i in range(torch.cuda.device_count()):
            free_mem, _ = torch.cuda.mem_get_info(i)
            free_per_gpu.append((free_mem, i))
        free_per_gpu.sort(reverse=True)
        target_gpu = free_per_gpu[0][1]
        print(f'  Picked GPU {target_gpu} with {free_per_gpu[0][0]/1e9:.2f}GB free')
        target_device = f'cuda:{target_gpu}'
    else:
        target_device = args.device

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        # NF4 + bf16 compute: avoids fp16 NaN underflow in trunk
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type='nf4',
        )
        esmfold = EsmForProteinFolding.from_pretrained(
            'facebook/esmfold_v1',
            quantization_config=quant,
            torch_dtype=torch.float32,
            device_map={'': int(target_device.split(':')[1])},
        )
        esmfold = esmfold.eval()
    else:
        esmfold = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', torch_dtype=dtype, low_cpu_mem_usage=True)
        esmfold = esmfold.eval()
        esmfold = esmfold.to(target_device).to(dtype)
        esmfold.esm = esmfold.esm.to(dtype)
    primary_input_device = target_device
    esmfold.trunk.set_chunk_size(args.chunk_size)

    tokenizer = AutoTokenizer.from_pretrained('facebook/esmfold_v1')
    print(f'ESMFold ready in {time.time()-t0:.1f}s (chunk_size={args.chunk_size}, dtype={args.dtype})')
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i} memory used: {torch.cuda.memory_allocated(i)/1e9:.2f}GB')

    # Load existing log if any
    log = {}
    if Path(args.log_path).exists():
        with open(args.log_path) as f:
            log = json.load(f)

    n_succ = 0
    t_start = time.time()
    for i, item in enumerate(items):
        acc = item['name']
        seq = item['seq']
        if len(seq) > args.max_seq_len:
            print(f'  [{i+1}/{len(items)}] {acc}: truncating from {len(seq)} to {args.max_seq_len} aa')
            seq = seq[:args.max_seq_len]
        t = time.time()
        # Try with progressively shorter lengths on OOM
        attempt_lens = [len(seq), int(len(seq) * 0.8), int(len(seq) * 0.6)]
        attempt_lens = [L for L in attempt_lens if L >= 10]
        success = False
        for try_idx, L in enumerate(attempt_lens):
            cur_seq = seq[:L]
            try:
                gc.collect(); torch.cuda.empty_cache()
                inputs = tokenizer([cur_seq], return_tensors='pt', add_special_tokens=False)
                inputs = {k: v.to(primary_input_device) for k, v in inputs.items()}
                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=False):
                        output = esmfold(**inputs)
                pdb_path = out_dir / f'{acc}.pdb'
                out_dict = {}
                for k in dir(output):
                    if k.startswith('_'):
                        continue
                    v = getattr(output, k, None)
                    if isinstance(v, torch.Tensor):
                        out_dict[k] = v
                plddt_mean = write_pdb_from_esmfold(esmfold, out_dict, cur_seq, pdb_path)
                print(f'[{i+1}/{len(items)}] {acc} (len={len(cur_seq)}): pLDDT_mean={plddt_mean:.2f}, in {time.time()-t:.1f}s (attempt {try_idx+1})')
                log.setdefault(acc, {})
                log[acc].update({
                    'pdb_path': str(pdb_path),
                    'plddt_mean': plddt_mean,
                    'seq_len_folded': len(cur_seq),
                    'seq_len': len(item['seq']),
                    'generated_seq': item['seq'],
                    'folded_seq': cur_seq,
                })
                n_succ += 1
                success = True
                break
            except Exception as e:
                err_str = repr(e)[:200]
                if try_idx < len(attempt_lens) - 1:
                    print(f'  [{i+1}/{len(items)}] {acc} try L={L} FAIL ({err_str[:80]}), retrying with shorter')
                    gc.collect(); torch.cuda.empty_cache()
                else:
                    print(f'[{i+1}/{len(items)}] {acc}: FAIL all attempts {err_str}')
                    log.setdefault(acc, {})
                    log[acc].update({'pdb_path': None, 'plddt_mean': None, 'esmfold_error': str(e)})
        # Aggressive cleanup to prevent fragmentation
        try:
            del output, out_dict, inputs
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        if (i + 1) % 5 == 0:
            print(f'== progress: {i+1}/{len(items)} done; elapsed={time.time()-t_start:.0f}s; succ={n_succ}')

    with open(args.log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'\nWrote {n_succ}/{len(items)} PDBs in {time.time()-t_start:.0f}s')
    print(f'Log updated at {args.log_path}')


if __name__ == '__main__':
    main()
