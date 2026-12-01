#!/usr/bin/env bash
# Experiment A: same data and settings as the baseline, 100,000 steps instead of 25,000
# (the cosine schedule is stretched to the new length; checkpoints at 25k/50k/75k/100k).
#   ./vla_lab/exp/a_train.sh            # about 7 h on this PC, nvidia-smi peak in $RUNS/vram_train_expA.csv
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
OUT="$RUNS/expA_steps100k"
[[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_expA.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$OUT" \
    --steps=100000 --policy.scheduler_decay_steps=100000 --save_freq=25000 "$@" 2>&1 | tee "$RUNS/train_expA.log"
