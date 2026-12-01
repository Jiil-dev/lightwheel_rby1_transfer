#!/usr/bin/env bash
# After both halves of an evaluation finished: overall table and failure stages.
#   ./vla_lab/exp/report.sh <eval-name>
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
NAME="${1:?evaluation name}"
./run_python.sh vla_lab/scripts/eval_summary.py --output "$RUNS/$NAME"
./run_python.sh vla_lab/scripts/failure_analysis.py --eval "$RUNS/$NAME" --md "$RUNS/$NAME/failure_analysis.md"   # written as failure_analysis.table.md
for H in A B; do
    if [[ -f "$RUNS/vram_${NAME}_$H.csv" ]]; then python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_${NAME}_$H.csv"; fi
done
