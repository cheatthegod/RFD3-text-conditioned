"""scTM-style self-consistency evaluation following RFD3 paper protocol.

Pipeline:
  for each input PDB (RFD3-generated backbone):
    1. Convert atom14-misformatted PDB -> proper backbone PDB (N/CA/C/O)
    2. ESM-IF1: backbone -> 8 designed AA sequences
    3. ESMFold: each AA sequence -> predicted structure
    4. RMSD: original backbone vs each prediction
    5. Pass criterion: min(RMSD over 8 seqs) < 1.5 Å

Outputs JSON with per-protein records: {acc, sequences, predicted_RMSDs, scRMSD_min, pass_strict, pass_loose}
"""
from __future__ import annotations
import argparse, json, gzip, io, re
from pathlib import Path
import numpy as np
import torch


def parse_atoms(pdb_path):
    coords = []
    opener = gzip.open if str(pdb_path).endswith('.gz') else open
    with opener(pdb_path, 'rt') as f:
        for line in f:
            if line.startswith('ATOM'):
                try:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError:
                    pass
    return np.array(coords)


def write_backbone_pdb(coords14, path, atoms_per_res=14):
    """Write N/CA/C/O backbone PDB from atom14 layout."""
    n_res = len(coords14) // atoms_per_res
    NAMES = ['N', 'CA', 'C', 'O']
    with open(path, 'w') as f:
        aid = 1
        for ri in range(n_res):
            for j in range(4):
                if ri * atoms_per_res + j >= len(coords14): break
                x, y, z = coords14[ri * atoms_per_res + j]
                f.write(f"ATOM  {aid:5d}  {NAMES[j]:<3s} ALA A{ri+1:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {NAMES[j][0]}\n")
                aid += 1
        f.write("END\n")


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


def get_ca_from_pdb(pdb_path):
    coords = []
    opener = gzip.open if str(pdb_path).endswith('.gz') else open
    with opener(pdb_path, 'rt') as f:
        for line in f:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                try:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError:
                    pass
    return np.array(coords)


def design_sequences_esm_if(esm_if_model, alphabet, bb_pdb_path, n_seqs=8, temperature=0.5):
    """Run ESM-IF1 inverse folding to design n_seqs sequences."""
    import esm.inverse_folding as ifold
    structure = ifold.util.load_structure(str(bb_pdb_path), 'A')
    coords, _seq = ifold.util.extract_coords_from_structure(structure)
    seqs = []
    for _ in range(n_seqs):
        seq = ifold.util.sample_sequence_in_complex(esm_if_model, [coords], 'A', temperature=temperature)
        seqs.append(seq)
    return seqs


def fold_with_esmfold(esmfold_model, tokenizer, sequence, device='cuda'):
    """Run ESMFold on a single sequence, return CA coords."""
    inputs = tokenizer([sequence], return_tensors='pt', add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = esmfold_model(**inputs)
    # outputs.positions: (recycle_steps, batch, residues, atoms, 3) — atom indices: 0=N,1=CA,2=C,3=CB,4=O...
    # ESMFold outputs atom14 layout, CA at index 1
    pos = outputs.positions[-1, 0]  # (residues, atoms, 3)
    ca = pos[:, 1, :].cpu().numpy()
    return ca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', required=True, help='Dir of input PDBs (atom14-mislabeled or proper backbone)')
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--n_seqs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=20, help='max proteins to evaluate')
    ap.add_argument('--rmsd_threshold_strict', type=float, default=1.5)
    ap.add_argument('--rmsd_threshold_loose', type=float, default=2.5)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}')

    print('loading ESM-IF1 (~142M)...')
    import esm
    esm_if_model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    esm_if_model = esm_if_model.eval().to(device)

    print('loading ESMFold v1...')
    from transformers import EsmForProteinFolding, AutoTokenizer
    esmfold = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', torch_dtype=torch.float16)
    esmfold = esmfold.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained('facebook/esmfold_v1')
    esmfold.esm = esmfold.esm.half()
    print('ESMFold ready')

    inp_dir = Path(args.input_dir)
    pdb_files = sorted(inp_dir.glob('*.pdb'))[:args.limit]
    print(f'evaluating {len(pdb_files)} PDBs from {inp_dir}')

    results = []
    import tempfile, time
    t0 = time.time()
    for i, pdb in enumerate(pdb_files):
        try:
            atoms = parse_atoms(pdb)
            if len(atoms) < 14: continue
            # Detect stride (might be 14 or different)
            n_atoms = len(atoms)
            # Try atom14 first
            stride = 14 if n_atoms % 14 == 0 else n_atoms // (n_atoms // 14)
            n_res = n_atoms // stride
            if n_res < 5 or n_res > 600:  # skip too short or too long
                continue

            with tempfile.TemporaryDirectory() as tmp:
                bb_path = Path(tmp) / 'bb.pdb'
                write_backbone_pdb(atoms, bb_path, atoms_per_res=stride)
                orig_ca = get_ca_from_pdb(bb_path)

                # Design sequences
                seqs = design_sequences_esm_if(esm_if_model, alphabet, bb_path, n_seqs=args.n_seqs, temperature=0.5)
                if not seqs: continue

                # Fold each, compute RMSD
                rmsds = []
                seq_ok = []
                for s in seqs:
                    if not s or any(c not in 'ACDEFGHIKLMNPQRSTVWY' for c in s):
                        rmsds.append(float('nan'))
                        seq_ok.append(s)
                        continue
                    if len(s) != n_res:
                        # length mismatch, skip
                        rmsds.append(float('nan'))
                        seq_ok.append(s)
                        continue
                    try:
                        pred_ca = fold_with_esmfold(esmfold, tokenizer, s, device=device)
                        r = kabsch_rmsd(pred_ca, orig_ca)
                        rmsds.append(r)
                        seq_ok.append(s)
                    except Exception as e:
                        rmsds.append(float('nan'))
                        seq_ok.append(s)

                rmsd_clean = [r for r in rmsds if not (r != r)]  # filter NaN
                sc_min = float(min(rmsd_clean)) if rmsd_clean else float('nan')
                pass_strict = sc_min < args.rmsd_threshold_strict
                pass_loose = sc_min < args.rmsd_threshold_loose
                results.append({
                    'pdb': pdb.name, 'L': n_res,
                    'rmsd_per_seq': rmsds,
                    'scRMSD_min': sc_min,
                    'pass_strict_1.5': pass_strict,
                    'pass_loose_2.5': pass_loose,
                    'n_valid_seqs': len(rmsd_clean),
                })
                dt = time.time() - t0
                print(f'  [{i+1}/{len(pdb_files)}] {pdb.name[:40]:40s} L={n_res:4d}  scRMSD_min={sc_min:.2f}A  '
                      f'pass1.5={pass_strict}  pass2.5={pass_loose}  ({dt:.0f}s elapsed)', flush=True)
        except Exception as e:
            print(f'  [{i+1}] {pdb.name}: ERR {e}', flush=True)
            continue

    # summary
    pass_strict = sum(1 for r in results if r['pass_strict_1.5'])
    pass_loose = sum(1 for r in results if r['pass_loose_2.5'])
    sc_rmsds = [r['scRMSD_min'] for r in results if r['scRMSD_min'] == r['scRMSD_min']]
    summary = {
        'n_evaluated': len(results),
        'pass_strict_1.5': f'{pass_strict}/{len(results)} ({pass_strict/max(1,len(results))*100:.1f}%)',
        'pass_loose_2.5': f'{pass_loose}/{len(results)} ({pass_loose/max(1,len(results))*100:.1f}%)',
        'scRMSD_median': float(np.median(sc_rmsds)) if sc_rmsds else None,
        'scRMSD_mean': float(np.mean(sc_rmsds)) if sc_rmsds else None,
        'scRMSD_min': float(min(sc_rmsds)) if sc_rmsds else None,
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
