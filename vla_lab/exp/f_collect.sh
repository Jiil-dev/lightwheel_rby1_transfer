#!/usr/bin/env bash
# Experiment F, step 1: new demonstrations of $F_TASKS (T2 T3 T10; T7 dropped by plan change 3), layout seeds from 1000.
#   GPU=0 ./vla_lab/exp/f_collect.sh takeover T2   # the A policy drives (re-plan 10), the oracle takes over; 20 approach + 20 miss + 10 held
#   GPU=0 ./vla_lab/exp/f_collect.sh control  T2   # count-matched control: 50 ordinary oracle demonstrations, same seed range
#   GPU=0 ./vla_lab/exp/f_collect.sh probe         # 12 held-out T2 approach-offset demonstrations (seeds 60-71) for diagnosis/probe_offset.py
# Without a task: all four, one after another. Extra arguments go to collect_oracle.py
# (e.g. --video-all <folder>, or for a test: --takeover-quota approach=2,miss=2,held=2 --max-attempts 40 --output <folder>).
# Output: $EXP_DATA/F/<task>/takeover, $EXP_DATA/Fc/<task>/extra (raw episodes in <name>_raw), $EXP_DATA/B_probe/T2/oracle.
# One GPU only (GPU=0 or 1): with both visible the policy is split over the GPUs and fails.
# EXPECT=<n> (set by the queue): fail unless the task ends with exactly n saved demonstrations.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
MODE="${1:-}"; shift || true
TASKS="$F_TASKS"
if [[ "${1:-}" =~ ^T[0-9]+$ ]]; then TASKS="$1"; shift; fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
run() {   # run <vram log name> <collect log> <collector arguments ...>
    local name="$1" log="$2"; shift 2
    scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_collect_$name.csv" -- \
        ./vla_lab/collect_oracle.sh "$@" 2>&1 | tee -a "$log"
}
saved() {   # saved <raw root>: with EXPECT set, the collection must hold exactly that many saved demonstrations
    [[ -n "${EXPECT:-}" ]] || return 0
    python - "$1/oracle_summary.json" "$EXPECT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("collected:", {k: s.get(k) for k in ("task", "attempts", "saved", "takeover_saved", "takeover_dropped", "failures_by_stage")})
sys.exit(0 if s["saved"] == int(sys.argv[2]) else 1)
PY
}
case "$MODE" in
    takeover)
        POLICY="$RUNS/$A_RUN/checkpoints/last/pretrained_model"
        [[ -f "$POLICY/model.safetensors" ]] || { echo "$POLICY 에 모델이 없습니다." >&2; exit 2; }
        for T in $TASKS; do
            mkdir -p "$EXP_DATA/F/$T"
            run "F_$T" "$EXP_DATA/F/$T/collect.log" --task "$T" --seed-start "$F_SEED_START" \
                --takeover-policy "$POLICY" --takeover-n-action-steps 10 --takeover-quota "$F_QUOTA" --takeover-fill \
                --max-attempts 300 --takeover-debug "$EXP_DATA/F/$T/takeover_frames" --output "$EXP_DATA/F/$T/takeover" "$@"
            saved "$EXP_DATA/F/$T/takeover_raw"
        done ;;
    control)
        for T in $TASKS; do
            mkdir -p "$EXP_DATA/Fc/$T"
            run "Fc_$T" "$EXP_DATA/Fc/$T/collect.log" --task "$T" --num-demos 50 --seed-start "$F_SEED_START" \
                --output "$EXP_DATA/Fc/$T/extra" "$@"
            saved "$EXP_DATA/Fc/$T/extra_raw"
        done ;;
    probe)
        mkdir -p "$EXP_DATA/B_probe/T2"
        run "probe_T2" "$EXP_DATA/B_probe/T2/collect.log" --task T2 --num-demos 12 --seed-start 60 \
            --approach-offset "$B_OFFSET" --output "$EXP_DATA/B_probe/T2/oracle" "$@"
        saved "$EXP_DATA/B_probe/T2/oracle_raw" ;;
    *) echo "usage: f_collect.sh takeover|control [task] | probe  [collect_oracle.py arguments]" >&2; exit 2 ;;
esac
