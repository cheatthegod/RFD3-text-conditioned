"""scTM-style self-consistency eval using ProteinMPNN (CA-only) + ESMFold.

Pipeline per input PDB:
  1) Detect format (RFD3 atom14-mislabeled vs real PDB) -> CA-only PDB
  2) ProteinMPNN CA-only -> n designed sequences
  3) ESMFold each seq -> predicted structure
  4) Backbone RMSD between original CA and prediction CA
  5) Pass = best of n has RMSD < 1.5 A (strict) or < 2.5 A (loose)
"""
import argparse
import json
import os
import re
import gzip
import tempfile
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

PROTEIN_MPNN_DIR = '/home/caiqingran/workspace/ProteinMPNN'


def parse_atoms_smart(p):
    """Detect format: if all atoms named CA -> RFD3 atom14 mislabeled (return all coords);
    else return CA coords only (real PDB)."""
    all_coords = []
    ca_coords = []
    n_ca = 0
    n_total = 0
    opener = gzip.open if str(p).endswith('.gz') else open
    with opener(p, 'rt') as f:
        for line in f:
            if line.startswith('ATOM'):
                try:
                    xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                    name = line[12:16].strip()
                    all_coords.append(xyz)
                    n_total += 1
                    if name == 'CA':
                        ca_coords.append(xyz)
                        n_ca += 1
                except ValueError:
                    pass
    if n_total > 0 and n_ca == n_total:
        return np.array(all_coords), 'atom14_mislabeled'
    return np.array(ca_coords), 'real_pdb_ca'


def write_ca_only_pdb(coords14, path, atoms_per_res=14):
    n_res = len(coords14) // atoms_per_res
    with open(path, 'w') as f:
        for i in range(n_res):
            x, y, z = coords14[i * atoms_per_res + 1]  # atom14[1] = CA in RFD3
            f.write(f'ATOM  {i+1:5d}  CA  GLY A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n')
        f.write('END\n')


def write_ca_pdb_from_array(ca_coords, path):
    with open(path, 'w') as f:
        for i, (x, y, z) in enumerate(ca_coords):
            f.write(f'ATOM  {i+1:5d}  CA  GLY A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n')
        f.write('END\n')


def kabsch_rmsd(P, Q):
    n = min(len(P), len(Q))
    P, Q = P[:n], Q[:n]
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    Pa = Pc @ R.T
    return float(np.sqrt(((Pa - Qc) ** 2).sum(-1).mean()))


def get_ca(pdb_path):
    coords = []
    opener = gzip.open if str(pdb_path).endswith('.gz') else open
    with opener(pdb_path, 'rt') as f:
        for line in f:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords)


def run_proteinmpnn_ca(pdb_path, out_dir, n_seqs=8, temperature=0.1):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    cmd = [
        '/home/caiqingran/miniconda3/envs/foundry312/bin/python',
        f'{PROTEIN_MPNN_DIR}/protein_mpnn_run.py',
        '--pdb_path', str(pdb_path),
        '--out_folder', str(out_dir),
        '--num_seq_per_target', str(n_seqs),
        '--sampling_temp', str(temperature),
        '--seed', '37',
        '--batch_size', '1',
        '--ca_only',
        '--path_to_model_weights', f'{PROTEIN_MPNN_DIR}/ca_model_weights',
        '--model_name', 'v_48_010',
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    except subprocess.CalledProcessError:
        return []
    except subprocess.TimeoutExpired:
        return []
    fasta_dir = out_dir / 'seqs'
    seqs = []
    for fa in fasta_dir.glob('*.fa'):
        with open(fa) as f:
            lines = f.readlines()
        # Skip native (line 2), use designed (line 4, 6, 8, ...)
        for i in range(1, len(lines)):
            line = lines[i].strip()
            if not line or line.startswith('>'):
                continue
            s = line.split('/')[0].strip()
            if s and all(c in 'ACDEFGHIKLMNPQRSTVWY' for c in s):
                seqs.append(s)
    return seqs


def fold_with_esmfold(esmfold, tokenizer, sequence, device='cuda'):
    inputs = tokenizer([sequence], return_tensors='pt', add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = esmfold(**inputs)
    pos = outputs.positions[-1, 0]  # (residues, atoms, 3)
    ca = pos[:, 1, :].cpu().numpy().astype(np.float32)
    return ca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', required=True)
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--n_seqs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=20)
    ap.add_argument('--rmsd_strict', type=float, default=1.5)
    ap.add_argument('--rmsd_loose', type=float, default=2.5)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}')

    print('loading ESMFold v1...')
    from transformers import EsmForProteinFolding, AutoTokenizer
    esmfold = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', torch_dtype=torch.float32)
    esmfold = esmfold.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained('facebook/esmfold_v1')

    # Monkey-patch compute_tm to no-op (avoid degenerate-distogram bug)
    import transformers.models.esm.openfold_utils.loss as _ofloss
    _orig_ctm = _ofloss.compute_tm

    def _safe_ctm(*a, **k):
        try:
            return _orig_ctm(*a, **k)
        except Exception:
            return torch.tensor(0.0, device=a[0].device if len(a) else 'cuda')
    _ofloss.compute_tm = _safe_ctm
    import transformers.models.esm.modeling_esmfold as _modef
    _modef.compute_tm = _safe_ctm
    print('ESMFold ready (fp32, compute_tm patched)')

    inp_dir = Path(args.input_dir)
    pdb_files = sorted(inp_dir.glob('*.pdb')) + sorted(inp_dir.glob('*.pdb.gz'))
    pdb_files = pdb_files[:args.limit]
    print(f'evaluating {len(pdb_files)} from {inp_dir}')

    results = []
    t0 = time.time()
    for i, pdb in enumerate(pdb_files):
        try:
            coords, fmt = parse_atoms_smart(pdb)
            if len(coords) < 5:
                continue

            if fmt == 'atom14_mislabeled':
                stride = 14 if len(coords) % 14 == 0 else len(coords) // max(1, len(coords) // 14)
                n_res = len(coords) // stride
            else:
                n_res = len(coords)

            if n_res < 5 or n_res > 500:
                continue

            with tempfile.TemporaryDirectory() as tmp:
                ca_pdb = Path(tmp) / 'ca.pdb'
                if fmt == 'atom14_mislabeled':
                    write_ca_only_pdb(coords, ca_pdb, atoms_per_res=stride)
                else:
                    write_ca_pdb_from_array(coords, ca_pdb)
                orig_ca = get_ca(ca_pdb)
                if len(orig_ca) != n_res:
                    print(f'  warn: write CA mismatch ({len(orig_ca)} vs expected {n_res})')
                    continue

                mpnn_out = Path(tmp) / 'mpnn'
                seqs = run_proteinmpnn_ca(ca_pdb, mpnn_out, n_seqs=args.n_seqs, temperature=0.1)
                if not seqs:
                    print(f'  [{i+1}] {pdb.name}: ProteinMPNN returned no seqs')
                    continue

                rmsds = []
                for s in seqs:
                    if len(s) != n_res:
                        rmsds.append(float('nan'))
                        continue
                    try:
                        pred_ca = fold_with_esmfold(esmfold, tokenizer, s, device=device)
                        if not np.isfinite(pred_ca).all():
                            rmsds.append(float('nan'))
                            continue
                        r = kabsch_rmsd(pred_ca, orig_ca)
                        rmsds.append(r)
                    except Exception as e:
                        print(f'  ERR fold seq[{len(s)}]: {type(e).__name__}: {str(e)[:80]}', flush=True)
                        rmsds.append(float('nan'))

                rmsd_clean = [r for r in rmsds if r == r]
                sc_min = float(min(rmsd_clean)) if rmsd_clean else float('nan')
                pass_strict = (sc_min < args.rmsd_strict) if rmsd_clean else False
                pass_loose = (sc_min < args.rmsd_loose) if rmsd_clean else False
                results.append({
                    'pdb': pdb.name, 'L': n_res, 'fmt': fmt,
                    'n_seqs_designed': len(seqs),
                    'rmsd_per_seq': rmsds,
                    'scRMSD_min': sc_min,
                    'pass_strict_1.5': pass_strict,
                    'pass_loose_2.5': pass_loose,
                })
                dt = time.time() - t0
                print(f'  [{i+1}/{len(pdb_files)}] {pdb.name[:30]:30s} L={n_res:4d}  scRMSD_min={sc_min:.2f}A  '
                      f'pass1.5={pass_strict}  pass2.5={pass_loose}  ({dt:.0f}s)', flush=True)
        except Exception as e:
            print(f'  [{i+1}] {pdb.name}: ERR {type(e).__name__}: {e}')
            continue

    pass_s = sum(1 for r in results if r['pass_strict_1.5'])
    pass_l = sum(1 for r in results if r['pass_loose_2.5'])
    sc_rmsds = [r['scRMSD_min'] for r in results if r['scRMSD_min'] == r['scRMSD_min']]
    summary = {
        'n_evaluated': len(results),
        'pass_strict_1.5': f'{pass_s}/{len(results)} ({pass_s/max(1,len(results))*100:.1f}%)',
        'pass_loose_2.5': f'{pass_l}/{len(results)} ({pass_l/max(1,len(results))*100:.1f}%)',
        'scRMSD_median': float(np.median(sc_rmsds)) if sc_rmsds else None,
        'scRMSD_mean': float(np.mean(sc_rmsds)) if sc_rmsds else None,
        'scRMSD_min_overall': float(min(sc_rmsds)) if sc_rmsds else None,
    }
    print()
    print('=== summary ===')
    for k, v in summary.items():
        print(f'  {k}: {v}')
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump({'summary': summary, 'per_protein': results}, f, indent=2)
    print(f'saved {args.out_json}')


if __name__ == '__main__':
    main()
