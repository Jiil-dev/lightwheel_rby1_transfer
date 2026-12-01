#!/usr/bin/env bash
# Experiment C, step 1: T4 demonstrations with a longer drawer pull (same seeds 0.. as the baseline).
#   ./vla_lab/exp/c_collect.sh          # about 15 min
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$EXP_DATA/C/T4"
scoped ./vla_lab/collect_oracle.sh --task T4 --num-demos 50 --seed-start 0 --t4-pull "$C_PULL" \
    --output "$EXP_DATA/C/T4/oracle" "$@" 2>&1 | tee -a "$EXP_DATA/C/T4/collect.log"
