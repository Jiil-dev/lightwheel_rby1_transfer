#!/usr/bin/env bash
# Evaluate one model on the 500 public episodes with two processes (this PC's memory allows two, not three).
# Two terminals, one half each:
#   ./vla_lab/exp/eval_half.sh A <run> <eval-name>      # GPU 0: T1 T2 T6 T5 T9
#   ./vla_lab/exp/eval_half.sh B <run> <eval-name>      # GPU 1: T4 T8 T3 T7 T10
# <run> is a folder under $RUNS (e.g. expA_steps100k, smolvla_t1_t10); the final checkpoint is evaluated.
# Extra arguments go to eval_smolvla.sh, e.g. --n-action-steps 10, or --tasks "T1 T8" to evaluate a subset.
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
case "${1:-}" in
    A) GPU=0; TASKS="T1 T2 T6 T5 T9" ;;
    B) GPU=1; TASKS="T4 T8 T3 T7 T10" ;;
    *) echo "usage: eval_half.sh A|B <run> <eval-name> [eval_smolvla.sh arguments]" >&2; exit 2 ;;
esac
HALF="$1"; RUN="${2:?run folder}"; NAME="${3:?evaluation name}"; shift 3
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks) TASKS="$2"; shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
POLICY="$RUNS/$RUN/checkpoints/last/pretrained_model"
[[ -f "$POLICY/model.safetensors" ]] || { echo "$POLICY 에 모델이 없습니다." >&2; exit 2; }
for T in $TASKS; do   # the evaluator overwrites an existing task folder: refuse instead
    [[ ! -e "$RUNS/$NAME/$T" ]] || { echo "$RUNS/$NAME/$T 이 이미 있습니다. 다른 평가 이름을 쓰십시오." >&2; exit 2; }
done
export CUDA_VISIBLE_DEVICES="$GPU"
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_${NAME}_$HALF.csv" -- \
    ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$RUNS/$NAME" --tasks "$TASKS" "${EXTRA[@]}" 2>&1 | tee -a "$RUNS/${NAME}_$HALF.log"
