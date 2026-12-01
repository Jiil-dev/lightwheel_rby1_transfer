#!/usr/bin/env bash
# Experiment B, step 1: demonstrations of the seven grasp tasks with the approach offset
# (the executed hand is led off target, the recorded action is the oracle's own command).
# Same seeds 0.. as the baseline. Two terminals, one group each (when nothing else uses the memory):
#   ./vla_lab/exp/b_collect.sh 1        # T9 T3              (about 3 h: T9 is slow)
#   ./vla_lab/exp/b_collect.sh 2        # T7 T10 T8 T1 T2    (about 3 h)
# or one terminal (while a training run is using 8 GB of memory, only one simulator fits):
#   ./vla_lab/exp/b_collect.sh all      # about 6 h
# or a single task:
#   ./vla_lab/exp/b_collect.sh T9
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
case "${1:-}" in
    1) TASKS="T9 T3" ;;
    2) TASKS="T7 T10 T8 T1 T2" ;;
    all) TASKS="T1 T2 T3 T8 T10 T7 T9" ;;
    T1|T2|T3|T7|T8|T9|T10) TASKS="$1" ;;
    *) echo "usage: b_collect.sh 1|2|all|<one of $B_TASKS>" >&2; exit 2 ;;
esac
shift
for T in $TASKS; do
    mkdir -p "$EXP_DATA/B/$T"
    scoped ./vla_lab/collect_oracle.sh --task "$T" --num-demos 50 --seed-start 0 --approach-offset "$B_OFFSET" \
        --output "$EXP_DATA/B/$T/oracle" "$@" 2>&1 | tee -a "$EXP_DATA/B/$T/collect.log"
done
