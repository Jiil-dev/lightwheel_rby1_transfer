#!/usr/bin/env bash
# Train on an experiment dataset with exactly the baseline settings (25,000 steps, batch 16, seed 1000).
#   ./vla_lab/exp/train_exp.sh B        # -> $RUNS/expB_offset      (about 1 h 50 min)
#   ./vla_lab/exp/train_exp.sh C        # -> $RUNS/expC_t4pull
#   GPU=1 ./vla_lab/exp/train_exp.sh C  # on the second GPU; extra arguments go to lerobot-train
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
case "${1:-}" in
    B) NAME=expB_offset ;;
    C) NAME=expC_t4pull ;;
    *) echo "usage: train_exp.sh B|C [lerobot-train arguments]" >&2; exit 2 ;;
esac
X="$1"; shift
OUT="$RUNS/$NAME"
[[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
export VLA_DATASET_ROOT="$EXP_DATA/$X/merged/RBY1-T1-T10-$X"
[[ -f "$VLA_DATASET_ROOT/meta/info.json" ]] || { echo "$VLA_DATASET_ROOT 가 없습니다 (먼저 ${X,,}_build.sh)." >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_$NAME.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$OUT" --dataset.repo_id="local/RBY1-T1-T10-$X" "$@" 2>&1 | tee "$RUNS/train_$NAME.log"
