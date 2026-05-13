#!/usr/bin/env bash
# v5 ckpt watcher — polls every 5min for new v5 ckpt, runs diagnostic
set -u
PY=/home/caiqingran/miniconda3/envs/foundry312/bin/python
LOGDIR=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v5
DIAG_DIR=$LOGDIR/diagnostics
WATCH_LOG=$LOGDIR/ckpt_watcher.log
mkdir -p $DIAG_DIR
echo "=== v5 ckpt watcher started $(date) ===" >> $WATCH_LOG
declare -A SEEN
while true; do
  CKPTS=$(find $LOGDIR -path '*/ckpt/epoch-*.ckpt' -not -path '*/smoke/*' 2>/dev/null | sort -u)
  for CKPT in $CKPTS; do
    if [ -z "${SEEN[$CKPT]+x}" ]; then
      SEEN[$CKPT]=1
      EPOCH=$(basename $CKPT .ckpt | sed 's/epoch-//')
      OUT=$DIAG_DIR/diag_epoch_${EPOCH}.txt
      echo "--- $(date) - new ckpt: $CKPT ---" >> $WATCH_LOG
      $PY -c "
import torch
ck = torch.load('$CKPT', map_location='cpu', weights_only=False)
sd = ck.get('shadow', ck.get('state_dict', ck.get('model', ck)))
if isinstance(sd, dict) and any(k.startswith('shadow.') for k in sd):
    sd = {k[len('shadow.'):]: v for k, v in sd.items() if k.startswith('shadow.')}
gates = {k: v.flatten().tolist() for k, v in sd.items() if 'cross_attn' in k and k.endswith('.gate')}
o_p   = {k: float(torch.linalg.norm(v)) for k, v in sd.items() if 'cross_attn' in k and k.endswith('.o_proj.weight')}
adaln = {k: float(torch.linalg.norm(v)) for k, v in sd.items() if 'ada_ln_zero' in k and 'modulation.weight' in k}
adabias = {k: float(torch.linalg.norm(v)) for k, v in sd.items() if 'ada_ln_zero' in k and 'modulation.bias' in k}
thp   = {k: float(torch.linalg.norm(v)) for k, v in sd.items() if 'text_hidden_projection.proj.weight' in k}
tp    = {k: float(torch.linalg.norm(v)) for k, v in sd.items() if 'text_projection.proj.weight' in k}
print('=== gates ===')
for k,v in sorted(gates.items()): print(f'  {k}: {v}')
print('=== o_proj norms ===')
for k,v in sorted(o_p.items()): print(f'  {k}: {v:.3f}')
print('=== AdaLN-Zero modulation.weight norms (per block) ===')
for k,v in sorted(adaln.items()): print(f'  {k}: {v:.3f}')
import statistics
if adaln:
    norms = list(adaln.values())
    print(f'  → mean: {sum(norms)/len(norms):.3f}, min: {min(norms):.3f}, max: {max(norms):.3f}')
print('=== AdaLN-Zero modulation.bias norms ===')
if adabias:
    norms = list(adabias.values())
    print(f'  mean: {sum(norms)/len(norms):.3f}, max: {max(norms):.3f}')
print('=== text_hidden_proj weight norm ===')
for k,v in thp.items(): print(f'  {k}: {v:.3f}')
print('=== text_projection (CLS path) weight norm ===')
for k,v in tp.items(): print(f'  {k}: {v:.3f}')

# Verdict
gate_alive = any(abs(g) > 1e-3 for vs in gates.values() for g in vs)
o_alive = any(v > 1.0 for v in o_p.values())
adaln_alive = any(v > 0.1 for v in adaln.values())
print(f'\n=== VERDICT ===')
print(f'gate moved? {gate_alive}    o_proj alive? {o_alive}    AdaLN-Zero alive? {adaln_alive}')
" > $OUT 2>&1
      tail -10 $OUT >> $WATCH_LOG
      echo >> $WATCH_LOG
    fi
  done
  sleep 300
done
