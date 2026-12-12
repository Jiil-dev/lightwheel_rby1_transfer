#!/usr/bin/env bash
# Team 07 evaluator: the same wrapper as eval_smolvla.sh, but it runs vla_lab/scripts/eval_smolvla_r2.py, which adds
# the fourth image (fovea_windows.json in the model folder), the object readout (20-D state when the model folder
# holds object_readout.npz) and the start-noise option (--noise zero, or eval_options.json in the model folder).
# For a model folder without these files it behaves as eval_smolvla.py. eval_smolvla.sh is unchanged; eval_smolvla.py only
# gained the optional fovea input of experiment E (a model folder without fovea_windows.json is evaluated as before).
#   ./vla_lab/eval_smolvla_r2.sh --policy-path <RUN_FOLDER>/checkpoints/last/pretrained_model --output <EVAL_DIR>
#   ./vla_lab/eval_smolvla_r2.sh --policy-path ... --output ... --tasks "T2 T3" --episodes 2 --noise zero
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$RBY_PROJECT_DIR/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
TASKS="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
OUTPUT=""
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks) TASKS="$2"; shift 2 ;;
        --output) OUTPUT="$2"; ARGS+=("$1" "$2"); shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
[[ -n "$OUTPUT" ]] || { echo "--output is required" >&2; exit 2; }
for T in $TASKS; do
    "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/eval_smolvla_r2.py" --task "$T" "${ARGS[@]}" \
        2>&1 | grep --line-buffered -E "^(POLICY|\[T|TASK_SUMMARY)|Error|Traceback" || true
    [[ -f "$OUTPUT/$T/summary.json" ]] || { echo "evaluation of $T failed (no $OUTPUT/$T/summary.json)" >&2; exit 1; }
done
"$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/eval_summary.py" --output "$OUTPUT"
