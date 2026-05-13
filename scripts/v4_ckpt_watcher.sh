#!/usr/bin/env bash
# v4 ckpt watcher: poll every 5min for first v4 ckpt, run diagnostic on first
# discovery + every subsequent epoch ckpt. Writes per-ckpt diagnostic to log.
#
# Run as: nohup bash v4_ckpt_watcher.sh > /dev/null 2>&1 &

set -u
PY=/home/caiqingran/miniconda3/envs/foundry312/bin/python
DIAG=/home/caiqingran/workspace/protein_design/cot_scripts/v4_ckpt_diagnose.py
LOGDIR=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4
WATCH_LOG="$LOGDIR/ckpt_watcher.log"
DIAG_DIR="$LOGDIR/diagnostics"
mkdir -p "$DIAG_DIR"

echo "=== v4 ckpt watcher started $(date) ===" >> "$WATCH_LOG"
echo "watching: $LOGDIR/**/ckpt/epoch-*.ckpt (excluding /smoke/)" >> "$WATCH_LOG"

declare -A SEEN

while true; do
  CKPTS=$(find "$LOGDIR" -path '*/ckpt/epoch-*.ckpt' -not -path '*/smoke/*' 2>/dev/null | sort -u)
  for CKPT in $CKPTS; do
    if [ -z "${SEEN[$CKPT]+x}" ]; then
      SEEN[$CKPT]=1
      EPOCH=$(basename "$CKPT" .ckpt | sed 's/epoch-//')
      OUT="$DIAG_DIR/diag_epoch_${EPOCH}.txt"
      JSON="$DIAG_DIR/diag_epoch_${EPOCH}.json"
      echo "--- $(date) - new ckpt: $CKPT ---" >> "$WATCH_LOG"
      "$PY" "$DIAG" --ckpt "$CKPT" --json-out "$JSON" > "$OUT" 2>&1
      RC=$?
      VERDICT=$(grep -oE 'VERDICT: [A-Z_]+' "$OUT" | head -1)
      echo "    -> rc=$RC  $VERDICT  diag=$OUT" >> "$WATCH_LOG"
      tail -8 "$OUT" >> "$WATCH_LOG"
      echo >> "$WATCH_LOG"
    fi
  done
  sleep 300
done
