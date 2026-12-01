#!/usr/bin/env bash
# Experiment B, step 2: convert the seven new task datasets and merge them with baseline T4, T5, T6.
#   ./vla_lab/exp/b_build.sh export "T9 T3"        # convert + validate some tasks (can run while others are collected)
#   ./vla_lab/exp/b_build.sh merge                 # after all seven are converted
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
case "${1:-}" in
    export)
        for T in ${2:-$B_TASKS}; do
            ./export_dataset.sh --output "$EXP_DATA/B/$T/oracle" --format rby1 --validate 2>&1 | tee -a "$EXP_DATA/B/$T/export.log"
        done ;;
    merge)
        INPUTS=()
        for T in $ALL_TASKS; do
            if [[ " $B_TASKS " == *" $T "* ]]; then INPUTS+=("$EXP_DATA/B/$T/oracle"); else INPUTS+=("$BASE_DATA/$T/oracle"); fi
        done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$EXP_DATA/B/merged/RBY1-T1-T10-B" --repo-id local/RBY1-T1-T10-B
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$EXP_DATA/B/merged/RBY1-T1-T10-B" | tee "$EXP_DATA/B/merged/summary.txt" ;;
    *) echo "usage: b_build.sh export [\"T1 T2 ...\"] | merge" >&2; exit 2 ;;
esac
