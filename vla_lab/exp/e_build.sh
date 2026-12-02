#!/usr/bin/env bash
# Experiment E: the baseline demonstrations again, with the fovea image as a fourth stream.
# Reads the baseline raw episodes (never writes there: logs go to $EXP_DATA/E/<task>/export_logs),
# writes $EXP_DATA/E/<task>/oracle and the merged set $EXP_DATA/E/merged/RBY1-T1-T10-E.
#   ./vla_lab/exp/e_build.sh export "T1 T2 T3"     # convert + validate some tasks (several terminals can share the ten tasks)
#   ./vla_lab/exp/e_build.sh merge                 # after all ten are converted
# Also for experiment C when both C and E go into the final model (needs the kept raw frames of C):
#   ./vla_lab/exp/e_build.sh export_c              # -> $EXP_DATA/C4/T4/oracle
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
[[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
case "${1:-}" in
    export)
        for T in ${2:-$ALL_TASKS}; do
            mkdir -p "$EXP_DATA/E/$T"
            ./export_dataset.sh --output "$EXP_DATA/E/$T/oracle" --raw-root "$BASE_DATA/$T/oracle_raw" \
                --log-dir "$EXP_DATA/E/$T/export_logs" --format rby1 --fovea-windows "$WIN" --validate 2>&1 | tee -a "$EXP_DATA/E/$T/export.log"
        done ;;
    export_c)
        mkdir -p "$EXP_DATA/C4/T4"
        ./export_dataset.sh --output "$EXP_DATA/C4/T4/oracle" --raw-root "$EXP_DATA/C/T4/oracle_raw" \
            --log-dir "$EXP_DATA/C4/T4/export_logs" --format rby1 --fovea-windows "$WIN" --validate 2>&1 | tee -a "$EXP_DATA/C4/T4/export.log" ;;
    merge)
        INPUTS=()
        for T in $ALL_TASKS; do INPUTS+=("$EXP_DATA/E/$T/oracle"); done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$EXP_DATA/E/merged/RBY1-T1-T10-E" --repo-id local/RBY1-T1-T10-E
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$EXP_DATA/E/merged/RBY1-T1-T10-E" | tee "$EXP_DATA/E/merged/summary.txt" ;;
    *) echo "usage: e_build.sh export [\"T1 T2 ...\"] | export_c | merge" >&2; exit 2 ;;
esac
