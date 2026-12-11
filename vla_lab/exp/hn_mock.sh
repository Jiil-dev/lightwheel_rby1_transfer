#!/usr/bin/env bash
# Mock run of the HN queue (hn_chain.sh): no simulator, no GPU, nothing under the real ~/vla_lab_runs or ~/datasets is
# read or written. It tests the order of the steps, the branches and the restarts, not the experiment.
#   ./vla_lab/exp/hn_mock.sh            # all scenarios (about 2 minutes)
#   ./vla_lab/exp/hn_mock.sh A          # one scenario: A B C D
# How: as r3_mock.sh. A sandbox (HOME = <sandbox>/home for the lanes) holds copies of the env files, r3_chain.sh and
# hn_chain.sh and FAKES of hn_exp.sh, hn_train.sh, the evaluator and the monitor. The real verdict_r3.py and
# verdict_hn.py are used. The main plan is given as finished: final model n (N + zero noise, 453 of 500).
#   A  lanes are started before the main plan's last runs are done and wait; the training dies once; one evaluation dies
#      once; gate PASS; rule ADOPT (+7) -> runs 2 and 3, both halves
#   B  gate NOT (HN below the final model on the selection tasks) -> KEEP, no other tasks, no further runs
#   C  N is not supported -> HN is not run at all
#   D  gate PASS, rule KEEP (+3) -> no further runs; then hn_adopt.go = ADOPT and the lanes are started again -> runs 2 and 3;
#      in a second pass hn_adopt.go = KEEP is written during run 2 -> run 3 is not started
set -uo pipefail
REAL_EXP="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REAL_DIAG="${DIAG:-$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis}"
WHICH="${1:-all}"
SB_ROOT="${MOCK_ROOT:-$(mktemp -d /tmp/hn_mock.XXXXXX)}"
FAILS=0

setup() {   # setup <scenario>: a fresh sandbox with the main plan finished (final model n)
    F0=$FAILS; SB="$SB_ROOT/$1"; mkdir -p "$SB"/{ctl,home/vla_lab_runs/chain_r2,home/datasets/vla_lab_exp/N,repo/vla_lab/exp,repo/vla_lab/scripts}
    R="$SB/home/vla_lab_runs"; CH2="$R/chain_r2"; CTL="$SB/ctl"
    cp "$REAL_EXP"/{env.sh,def_env.sh,r2_env.sh,r3_env.sh,r3_chain.sh,hn_env.sh,hn_chain.sh} "$SB/repo/vla_lab/exp/"
    cat > "$SB/repo/vla_lab/scripts/mockmon.py" <<'PY'
import subprocess, sys
a = sys.argv[1:]; out = a[a.index("--out") + 1]; cmd = a[a.index("--") + 1:]
open(out, "w").write("time,total_mib,processes\n")
sys.exit(subprocess.call(cmd))
PY
    cat > "$SB/repo/vla_lab/eval_mock.sh" <<'SH'
#!/usr/bin/env bash
# fake evaluator (as in r3_mock.sh): successes from ctl/succ ("<eval> <task> <k>", default 40); ctl/die makes it die
TASKS=""; OUT=""; NOISE="noise-on"
while [[ $# -gt 0 ]]; do case "$1" in --tasks) TASKS="$2"; shift 2 ;; --output) OUT="$2"; shift 2 ;; --policy-path) POL="$2"; shift 2 ;;
    --noise) NOISE="noise-$2"; shift 2 ;; *) shift ;; esac; done
NAME="$(basename "$OUT")"
for T in $TASKS; do
    mkdir -p "$OUT/$T"
    LEFT=$(awk -v n="$NAME" -v t="$T" '$1==n && $2==t {print $3}' "$MOCK_CTL/die" 2>/dev/null | tail -1)
    if [[ -n "$LEFT" && "$LEFT" -gt 0 ]]; then
        sed -i "s/^$NAME $T $LEFT\$/$NAME $T $((LEFT - 1))/" "$MOCK_CTL/die"
        echo partial > "$OUT/$T/episode_seed100000.npz"; echo "mock: $NAME/$T dies"; exit 1
    fi
    K=$(awk -v n="$NAME" -v t="$T" '$1==n && $2==t {print $3}' "$MOCK_CTL/succ" 2>/dev/null | tail -1)
    python - "$OUT/$T" "${K:-40}" <<'PY'
import json, sys
d, k = sys.argv[1], int(sys.argv[2])
json.dump([{"seed": 100000 + i, "success": i < k} for i in range(50)], open(d + "/episodes.json", "w"))
json.dump({"successes": k, "episodes": 50}, open(d + "/summary.json", "w"))
PY
    echo "$NAME $T $NOISE $(basename "$(dirname "$(dirname "$(dirname "$POL")")")")" >> "$MOCK_CTL/evals.log"
    sleep "${MOCK_EVAL_SLEEP:-0.3}"
done
SH
    cat > "$SB/repo/vla_lab/exp/hn_exp.sh" <<'SH'
#!/usr/bin/env bash
# fake hn_exp.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
echo "$*" >> "$MOCK_CTL/hn_exp.log"
case "${1:-}" in
    build) [[ ! -e "$HN_DATA/recipe.env" ]] || exit 2
           mkdir -p "$HN_DATA/merged"; source "$N_DATA/recipe.env"; printf 'HN_N=1\nHN_C=%s\nHN_CLOSE=%s\n' "$R3_C" "$R3_CLOSE" > "$HN_DATA/recipe.env" ;;
    check) [[ -f "$HN_DATA/recipe.env" ]] ;;
    *) exit 2 ;;
esac
SH
    cat > "$SB/repo/vla_lab/exp/hn_train.sh" <<'SH'
#!/usr/bin/env bash
# fake hn_train.sh: ctl/train_fail holds how many times the training still dies (leaving its folder behind)
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
OUT="$RUNS/$HN_RUN"
[[ ! -e "$OUT" ]] || { echo "$OUT exists"; exit 2; }
mkdir -p "$OUT/checkpoints/last/pretrained_model"
LEFT=$(cat "$MOCK_CTL/train_fail" 2>/dev/null || echo 0)
if (( LEFT > 0 )); then echo $((LEFT - 1)) > "$MOCK_CTL/train_fail"; echo "mock: the training dies"; exit 1; fi
python vla_lab/scripts/mockmon.py --out "$RUNS/vram_train_mock.csv" -- sleep "${MOCK_TRAIN_SLEEP:-1}"
touch "$OUT/checkpoints/last/pretrained_model/model.safetensors"
SH
    chmod +x "$SB/repo/vla_lab/eval_mock.sh" "$SB/repo/vla_lab/exp/"*.sh
    for M in expE_fovea expH_state expN_t3fix; do mkdir -p "$R/$M/checkpoints/last/pretrained_model"; touch "$R/$M/checkpoints/last/pretrained_model/model.safetensors"; done
    : > "$CTL/succ"; : > "$CTL/die"; : > "$CTL/evals.log"; : > "$CTL/hn_exp.log"; echo 0 > "$CTL/train_fail"; : > "$CH2/FAILED"
    printf 'R3_N=1\nR3_C=1\nR3_CLOSE=90\n' > "$SB/home/datasets/vla_lab_exp/N/recipe.env"
    # the finished main plan: E + zero noise 433, N + zero noise 453 (selection tasks 168), H supported; final model n
    succ eval_expE_sel4_z T2 44 T3 27 T7 45 T10 40; fake_eval eval_expE_sel4_z "T2 T3 T7 T10"
    succ eval_expE_rest6_z T1 49 T4 44 T5 44 T6 50 T8 49 T9 41; fake_eval eval_expE_rest6_z "T1 T4 T5 T6 T8 T9"
    succ eval_expN_z_r1 T2 44 T3 40 T7 44 T10 40 T1 49 T4 50 T5 45 T6 50 T8 49 T9 42; fake_eval eval_expN_z_r1 "T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
    echo SUPPORT > "$CH2/n_verdict.result"; echo "two-run mean difference -> SUPPORT (count rule)" > "$CH2/h_verdict2.log"; touch "$CH2/h_verdict2.done"
    echo n > "$CH2/final3.rule"
    : > "$CTL/evals.log"
}
succ() { local n="$1"; shift; while [[ $# -gt 1 ]]; do echo "$n $1 $2" >> "$CTL/succ"; shift 2; done; }
menv() { env HOME="$SB/home" MOCK_CTL="$CTL" DIAG="$REAL_DIAG" POLL=1 HEAVY_HOLD=1 RETRY_WAIT=1 WATCH_POLL=1 \
             VRAM_MON=vla_lab/scripts/mockmon.py HEAVY_PATTERN='vla_lab/scripts/mockmon.py --out' EVAL_SCRIPT=./vla_lab/eval_mock.sh \
             MOCK_EVAL_SLEEP="${MOCK_EVAL_SLEEP:-0.3}" "$@"; }
fake_eval() { ( cd "$SB/repo" && menv ./vla_lab/eval_mock.sh --policy-path "$R/x/checkpoints/last/pretrained_model" --output "$R/$1" --tasks "$2" ) > /dev/null; }
lane() { ( cd "$SB/repo" && menv "$SB/repo/vla_lab/exp/hn_chain.sh" "$1" ) > "$SB/lane_$1.$(date +%s%N).out" 2>&1 & }
main_done() { touch "$CH2/n_r3_A.done" "$CH2/n_r3_B.done"; }
wait_lanes() {
    local t=0
    while pgrep -f "$SB/repo/vla_lab/exp/hn_chain.sh" > /dev/null; do sleep 1; t=$((t + 1)); (( t < $1 )) || { echo "  TIMEOUT after $1 s"; pkill -f "$SB/repo/vla_lab/exp/hn_chain.sh"; return 1; }; done
}
wait_log() { local t=0; until grep -qE -- "$1" "$CH2/chain.log" 2>/dev/null; do sleep 0.5; t=$((t + 1)); (( t < 2 * ${2:-120} )) || { echo "  TIMEOUT waiting for '$1'"; return 1; }; done; }
ok() { if eval "$2"; then echo "  ok    $1"; else echo "  FAIL  $1   [$2]"; FAILS=$((FAILS + 1)); fi; }
done_() { [[ -f "$CH2/$1.done" ]]; }
no_() { [[ ! -e "$CH2/$1.done" && ! -e "$CH2/$1.failed" ]]; }
tasks_of() { grep -c "^$1 " "$CTL/evals.log"; }
all_zero_hn() { ! grep -q "noise-on" "$CTL/evals.log" && ! grep -v " expHN_state$" "$CTL/evals.log" | grep -q .; }
finish() {
    if (( FAILS > F0 )); then echo "--- chain.log of scenario $1"; sed 's/^/    /' "$CH2/chain.log"; echo "--- lane output"; tail -n 20 "$SB"/lane_*.out
    else echo "  ($(wc -l < "$CH2/chain.log") lines in chain.log, $(wc -l < "$CTL/evals.log") task evaluations)"; fi
}

scenario_A() {
    setup A; echo "scenario A: lanes wait for the main plan; training dies once; an evaluation dies once; gate PASS; ADOPT"
    succ eval_expHN_z_r1 T2 49 T3 40 T7 44 T10 40 T1 49 T4 50 T5 45 T6 50 T8 49 T9 44      # sel 173 vs 168; total 460 vs 453
    echo 1 > "$CTL/train_fail"; echo "eval_expHN_z_r1 T3 1" > "$CTL/die"
    lane a; lane b; sleep 4
    ok "nothing starts before the main plan's last runs are done" '! grep -q build "$CTL/hn_exp.log" && no_ hn_build'
    main_done
    wait_lanes 240
    ok "data built and checked once" '[[ "$(grep -c build "$CTL/hn_exp.log")" == 1 ]] && done_ hn_check'
    ok "training died once, its folder was set aside, the second try made the model" 'grep -q "HN training failed once" "$CH2/chain.log" && done_ hn_train2 && ls "$R" | grep -q "expHN_state_dead_" && grep -q "HN_N=1 HN_C=1" "$CH2/hn_ready"'
    ok "T3 died once and was retried; T2 kept" 'grep -q "retry hn_r1_X1" "$CH2/chain.log" && ls "$R/_void_r3" | grep -q "eval_expHN_z_r1_T3" && [[ $(tasks_of "eval_expHN_z_r1 T2") == 1 ]]'
    ok "gate PASS, all ten tasks, rule ADOPT" '[[ "$(cat "$CH2/hn_gate.result")" == PASS ]] && [[ $(ls "$R/eval_expHN_z_r1" | grep -c "^T") == 10 ]] && [[ "$(cat "$CH2/hn_adopt.rule")" == ADOPT ]]'
    ok "runs 2 and 3 complete on both halves" 'done_ hn_r3_A && done_ hn_r3_B && [[ $(ls "$R/eval_expHN_z_r2" | grep -c "^T") == 10 ]] && [[ $(ls "$R/eval_expHN_z_r3" | grep -c "^T") == 10 ]]'
    ok "every evaluation used the HN model with --noise zero" 'all_zero_hn'
    ok "three-run statistics" '( cd "$REAL_DIAG" && HOME="$SB/home" python verdict_hn.py final3 ) | grep -q "runs 92.0 %, 80.0 %, 80.0 %"'
    ( cd "$SB/repo" && menv timeout 30 "$SB/repo/vla_lab/exp/hn_chain.sh" status ) > "$SB/status.out" 2>&1
    ok "status shows the HN files" 'grep -q "hn_adopt.rule: ADOPT" "$SB/status.out" && grep -q "eval_expHN_z_r1 complete" "$SB/status.out"'
    finish A
}
scenario_B() {
    setup B; echo "scenario B: gate NOT -> the final model stays"
    succ eval_expHN_z_r1 T2 47 T3 36 T7 43 T10 40                                          # sel 166 < 168
    main_done
    ( cd "$SB/repo" && menv "$SB/repo/vla_lab/exp/hn_chain.sh" watch 1 ) > "$SB/watch.out" 2>&1 &
    sleep 2; lane a; lane b
    wait_lanes 180
    ok "gate NOT, rule KEEP, no adoption step" '[[ "$(cat "$CH2/hn_gate.result")" == NOT ]] && [[ "$(cat "$CH2/hn_adopt.rule")" == KEEP ]] && no_ hn_adopt'
    ok "only the four selection tasks were evaluated, no further runs" '[[ $(ls "$R/eval_expHN_z_r1" | grep -c "^T") == 4 ]] && [[ ! -e "$R/eval_expHN_z_r2" ]] && done_ hn_run1'
    sleep 2
    ok "watch returned at the first watched HN step" 'grep -qE "hn_(build|check)\.done" "$SB/watch.out" && grep -q "== HN files" "$SB/watch.out"'
    finish B
}
scenario_C() {
    setup C; echo "scenario C: N is not supported -> HN is not run"
    echo NOT > "$CH2/n_verdict.result"; echo ez > "$CH2/final3.rule"; touch "$CH2/ez_r3_A.done" "$CH2/ez_r3_B.done"
    lane a; lane b
    wait_lanes 60
    ok "no data, no training, no evaluation" '! grep -q . "$CTL/hn_exp.log" && no_ hn_train && [[ ! -s "$CTL/evals.log" ]] && grep -q "not both supported" "$CH2/hn_out"'
    ok "both lanes finished" '[[ $(grep -c "lane hn . finished" "$CH2/chain.log") == 2 ]]'
    finish C
}
scenario_D() {
    setup D; echo "scenario D: rule KEEP (+3); the researcher's ADOPT starts the runs; a later KEEP stops them"
    succ eval_expHN_z_r1 T2 49 T3 38 T7 44 T10 40 T1 49 T4 50 T5 45 T6 50 T8 49 T9 42      # sel 171; total 456 vs 453: +3
    main_done; lane a; lane b
    wait_lanes 180
    ok "gate PASS, rule KEEP, no further runs" '[[ "$(cat "$CH2/hn_gate.result")" == PASS ]] && [[ "$(cat "$CH2/hn_adopt.rule")" == KEEP ]] && [[ ! -e "$R/eval_expHN_z_r2" ]]'
    echo ADOPT > "$CH2/hn_adopt.go"
    MOCK_EVAL_SLEEP=1.5; lane a; lane b
    wait_log "start hn_r2_A" 60; wait_log "start hn_r2_B" 60
    echo KEEP > "$CH2/hn_adopt.go"
    wait_lanes 180; MOCK_EVAL_SLEEP=0.3
    ok "after ADOPT the lanes skipped the done steps and ran run 2" 'grep -q "skip  hn_r1_X1" "$CH2/chain.log" && done_ hn_r2_A && done_ hn_r2_B'
    ok "after KEEP run 3 was not started" 'no_ hn_r3_A && no_ hn_r3_B && [[ ! -e "$R/eval_expHN_z_r3" ]] && grep -q "decision KEEP: no further HN runs" "$CH2/chain.log"'
    finish D
}

command -v python > /dev/null || { echo "python not found (conda activate vla-lab)"; exit 2; }
echo "sandbox: $SB_ROOT"
for S in A B C D; do
    if [[ "$WHICH" == all || "$WHICH" == "$S" ]]; then "scenario_$S"; fi
done
if (( FAILS == 0 )); then echo "PASS hn_mock ($WHICH)"; else echo "FAILED checks: $FAILS (sandbox kept: $SB_ROOT)"; exit 1; fi
