#!/usr/bin/env bash
# Experiment C, step 2: convert the new T4 demonstrations and merge them with the nine baseline tasks.
#   ./vla_lab/exp/c_build.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
./export_dataset.sh --output "$EXP_DATA/C/T4/oracle" --format rby1 --validate 2>&1 | tee -a "$EXP_DATA/C/T4/export.log"
INPUTS=()
for T in $ALL_TASKS; do
    if [[ "$T" == "T4" ]]; then INPUTS+=("$EXP_DATA/C/T4/oracle"); else INPUTS+=("$BASE_DATA/$T/oracle"); fi
done
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
    --output "$EXP_DATA/C/merged/RBY1-T1-T10-C" --repo-id local/RBY1-T1-T10-C
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$EXP_DATA/C/merged/RBY1-T1-T10-C" | tee "$EXP_DATA/C/merged/summary.txt"
