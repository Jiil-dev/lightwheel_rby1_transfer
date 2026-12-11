#!/usr/bin/env bash
# Mock run of the round-3 queue (r3_chain.sh): no simulator, no GPU, and nothing under the real ~/vla_lab_runs or
# ~/datasets is read or written. It tests the order of the steps, the branches and the restarts, not the experiments.
#   ./vla_lab/exp/r3_mock.sh            # all scenarios (about 4 minutes)
#   ./vla_lab/exp/r3_mock.sh A          # one scenario: A B C D E
# How: a sandbox folder (HOME is set to <sandbox>/home for the lanes) holds copies of env.sh, def_env.sh, r2_env.sh,
# r3_env.sh and r3_chain.sh and FAKES of n_exp.sh, r3_train.sh, the evaluator and the monitor. The real verdict_r3.py
# is used; it reads ~/vla_lab_runs, which is the sandbox. The fakes take their behaviour from <sandbox>/ctl.
# The heavy-process counter of the mock looks for its own monitor name, so the real lanes and the mock do not see each other.
#   A  trial passes, C in, N supported (one evaluation dies once and is retried), H supported but below the gate -> n
#   B  trial fails with both directions, C out: no training; H supported and passes the gate -> h
#   C  training dies once; N not supported; H not supported -> ez; then final3.go = e overrides the rule
#   D  trial fails, C in: E + C is trained (no selection verdict); an evaluation dies twice, the lane stops and is started again -> n
#   E  the one-pose check fails: the lane stops; n_skip + restart; no C verdict by the deadline -> nothing to train -> ez
set -uo pipefail
REAL_EXP="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REAL_DIAG="${DIAG:-$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis}"
WHICH="${1:-all}"
SB_ROOT="${MOCK_ROOT:-$(mktemp -d /tmp/r3_mock.XXXXXX)}"
FAILS=0

setup() {   # setup <scenario>: a fresh sandbox
    F0=$FAILS; SB="$SB_ROOT/$1"; mkdir -p "$SB"/{ctl,home/vla_lab_runs/chain_r2,home/datasets/vla_lab_exp,repo/vla_lab/exp,repo/vla_lab/scripts}
    R="$SB/home/vla_lab_runs"; CH2="$R/chain_r2"; CTL="$SB/ctl"
    cp "$REAL_EXP"/{env.sh,def_env.sh,r2_env.sh,r3_env.sh,r3_chain.sh} "$SB/repo/vla_lab/exp/"
    cat > "$SB/repo/vla_lab/scripts/mockmon.py" <<'PY'
import subprocess, sys
a = sys.argv[1:]; out = a[a.index("--out") + 1]; cmd = a[a.index("--") + 1:]
open(out, "w").write("time,total_mib,processes\n")
sys.exit(subprocess.call(cmd))
PY
    cat > "$SB/repo/vla_lab/eval_mock.sh" <<'SH'
#!/usr/bin/env bash
# fake evaluator: writes <output>/<task>/{episodes.json,summary.json}; successes from ctl/succ ("<eval> <task> <k>", default 40);
# ctl/die ("<eval> <task> <times>") makes it leave an incomplete task folder and exit 1 that many times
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
    cat > "$SB/repo/vla_lab/exp/n_exp.sh" <<'SH'
#!/usr/bin/env bash
# fake n_exp.sh: ctl/try holds "<angle> <saved of 10>" lines; ctl/checkt3 holds ok or fail
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_env.sh"
echo "$*" >> "$MOCK_CTL/n_exp.log"
case "${1:-}" in
    trycollect)
        [[ ! -s "$CH2/n_close" ]] || { echo "angle already chosen"; exit 0; }
        for C in "$N_CLOSE_FIRST" "$N_CLOSE_SECOND"; do
            S=$(awk -v a="$C" '$1==a {print $2}' "$MOCK_CTL/try")
            echo "N TRY close $C deg: ${S:-0} of $N_TRY saved"
            if (( ${S:-0} >= N_TRY_PASS )); then echo "$C" > "$CH2/n_close"; sleep 0.5; exit 0; fi
        done
        exit 4 ;;
    c4) mkdir -p "$N4/meta"; echo '{}' > "$N4/meta/info.json" ;;
    checkt3) [[ "$(cat "$MOCK_CTL/checkt3")" == ok ]] ;;
    build) shift; mkdir -p "$N_DATA/merged"; for KV in "$@"; do declare "${KV%%=*}=${KV#*=}"; done
           [[ ! -e "$N_DATA/recipe.env" ]] || exit 2
           printf 'R3_N=%s\nR3_C=%s\nR3_CLOSE=%s\n' "$N" "$C" "$(cat "$CH2/n_close" 2>/dev/null || echo none)" > "$N_DATA/recipe.env" ;;
    check) [[ -f "$N_DATA/recipe.env" ]] ;;
    *) exit 2 ;;
esac
SH
    cat > "$SB/repo/vla_lab/exp/r3_train.sh" <<'SH'
#!/usr/bin/env bash
# fake r3_train.sh: ctl/train_fail holds how many times the training still dies (leaving its folder behind)
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_env.sh"
OUT="$RUNS/$N_RUN"
[[ ! -e "$OUT" ]] || { echo "$OUT exists"; exit 2; }
mkdir -p "$OUT/checkpoints/last/pretrained_model"
LEFT=$(cat "$MOCK_CTL/train_fail" 2>/dev/null || echo 0)
if (( LEFT > 0 )); then echo $((LEFT - 1)) > "$MOCK_CTL/train_fail"; echo "mock: the training dies"; exit 1; fi
python vla_lab/scripts/mockmon.py --out "$RUNS/vram_train_mock.csv" -- sleep "${MOCK_TRAIN_SLEEP:-1}"
touch "$OUT/checkpoints/last/pretrained_model/model.safetensors"
SH
    chmod +x "$SB/repo/vla_lab/eval_mock.sh" "$SB/repo/vla_lab/exp/"*.sh
    for M in expE_fovea expH_state expB_offset; do mkdir -p "$R/$M/checkpoints/last/pretrained_model"; touch "$R/$M/checkpoints/last/pretrained_model/model.safetensors"; done
    : > "$CTL/succ"; : > "$CTL/die"; : > "$CTL/evals.log"; : > "$CTL/n_exp.log"; echo ok > "$CTL/checkt3"; echo 0 > "$CTL/train_fail"; : > "$CH2/FAILED"
    # what exists before round 3: E and E + zero noise on the four selection tasks (135 and 156), E's own six tasks (round-2 lane s2b)
    succ eval_expE_sel4 T2 40 T3 22 T7 35 T10 38; fake_eval eval_expE_sel4 "T2 T3 T7 T10"
    succ eval_expE_sel4_z T2 44 T3 27 T7 45 T10 40; fake_eval eval_expE_sel4_z "T2 T3 T7 T10"
    succ eval_expE_rest6 T1 49 T4 43 T5 44 T6 50 T8 49 T9 40; fake_eval eval_expE_rest6 "T1 T4 T5 T6 T8 T9"; touch "$CH2/e_rest6.done"      # E 410
    succ eval_expE_rest6_z T1 49 T4 44 T5 44 T6 50 T8 49 T9 41                                                                         # E + zero 433
    : > "$CTL/evals.log"
}
succ() { local n="$1"; shift; while [[ $# -gt 1 ]]; do echo "$n $1 $2" >> "$CTL/succ"; shift 2; done; }
menv() { env HOME="$SB/home" MOCK_CTL="$CTL" DIAG="$REAL_DIAG" POLL=1 HEAVY_HOLD=1 RETRY_WAIT=1 WATCH_POLL=1 \
             VRAM_MON=vla_lab/scripts/mockmon.py HEAVY_PATTERN='vla_lab/scripts/mockmon.py --out' EVAL_SCRIPT=./vla_lab/eval_mock.sh \
             CUT1="${MOCK_CUT1:-2099-01-01}" CUT_C="${MOCK_CUT_C:-2099-01-01}" MOCK_EVAL_SLEEP="${MOCK_EVAL_SLEEP:-0.3}" "$@"; }
fake_eval() { ( cd "$SB/repo" && menv ./vla_lab/eval_mock.sh --policy-path "$R/x/checkpoints/last/pretrained_model" --output "$R/$1" --tasks "$2" ) > /dev/null; }
lane() { ( cd "$SB/repo" && menv "$SB/repo/vla_lab/exp/r3_chain.sh" "$1" ) > "$SB/lane_$1.$(date +%s%N).out" 2>&1 & }
c_verdict() { echo "$1" > "$CH2/c_verdict.log"; touch "$CH2/c_verdict.done"; }      # "C GOES INTO ..." or "C stays out ..."
h_verdict() { echo "two-run mean difference -> $1" > "$CH2/h_verdict2.log"; touch "$CH2/h_verdict2.done"; }   # SUPPORT (count rule) | NOT SUPPORTED (below +11)
wait_lanes() {   # wait_lanes <seconds>: until no mock lane is left
    local t=0
    while pgrep -f "$SB/repo/vla_lab/exp/r3_chain.sh" > /dev/null; do sleep 1; t=$((t + 1)); (( t < $1 )) || { echo "  TIMEOUT after $1 s"; pkill -f "$SB/repo/vla_lab/exp/r3_chain.sh"; return 1; }; done
}
wait_log() { local t=0; until grep -qE -- "$1" "$CH2/chain.log" 2>/dev/null; do sleep 0.5; t=$((t + 1)); (( t < 2 * ${2:-120} )) || { echo "  TIMEOUT waiting for '$1'"; return 1; }; done; }
ok() { if eval "$2"; then echo "  ok    $1"; else echo "  FAIL  $1   [$2]"; FAILS=$((FAILS + 1)); fi; }
done_() { [[ -f "$CH2/$1.done" ]]; }
no_() { [[ ! -e "$CH2/$1.done" && ! -e "$CH2/$1.failed" ]]; }
tasks_of() { grep -c "^$1 " "$CTL/evals.log"; }
zero_everywhere() {   # every round-3 evaluation but B's and E-with-noise ran with --noise zero
    ! grep -vE "^(eval_expB_n50|eval_expE_r[23]) " "$CTL/evals.log" | grep -q "noise-on" && ! grep -E "^(eval_expB_n50|eval_expE_r[23]) " "$CTL/evals.log" | grep -q "noise-zero"
}
finish() {   # the queue's log, in full only when a check of this scenario failed
    if (( FAILS > F0 )); then echo "--- chain.log of scenario $1"; sed 's/^/    /' "$CH2/chain.log"; echo "--- lane output"; tail -n 20 "$SB"/lane_*.out
    else echo "  ($(wc -l < "$CH2/chain.log") lines in chain.log, $(wc -l < "$CTL/evals.log") task evaluations)"; fi
}

scenario_A() {
    setup A; echo "scenario A: trial passes, C in, N supported (one evaluation dies once), H supported but below the gate"
    echo "90 9" > "$CTL/try"; h_verdict "SUPPORT (count rule)"
    succ eval_expN_z_r1 T2 44 T3 40 T7 44 T10 40 T1 49 T4 50 T5 45 T6 50 T8 49 T9 42        # sel 168, total 453
    succ eval_expH_sel4_z T2 47 T3 33 T7 46 T10 41                                         # 167 < 168: gate NOT
    echo "eval_expN_z_r1 T3 1" > "$CTL/die"
    lane n; lane z; sleep 3; c_verdict "-> C GOES INTO the round-2 final model"
    wait_lanes 240
    ok "angle 90 chosen" '[[ "$(cat "$CH2/n_close")" == 90 ]]'
    ok "built with N=1 C=1" 'grep -q "build N=1 C=1" "$CTL/n_exp.log" && grep -q "R3_N=1 R3_C=1" "$CH2/n_ready"'
    ok "T3 died once, was set aside and retried; T2 kept" 'grep -q "retry n_r1_X1" "$CH2/chain.log" && ls "$R/_void_r3" | grep -q "eval_expN_z_r1_T3" && [[ $(tasks_of "eval_expN_z_r1 T2") == 1 ]]'
    ok "N verdict SUPPORT, all ten tasks evaluated" '[[ "$(cat "$CH2/n_verdict.result")" == SUPPORT ]] && [[ $(ls "$R/eval_expN_z_r1" | grep -c "^T") == 10 ]]'
    ok "H gate NOT, H's six tasks not evaluated" '[[ "$(cat "$CH2/hz_gate.result")" == NOT ]] && [[ ! -e "$R/eval_expH_rest6_z" ]]'
    ok "rule chose n" '[[ "$(cat "$CH2/final3.rule")" == n ]]'
    ok "runs 2 and 3 of n on both halves, B once" 'done_ n_r2_A && done_ n_r3_A && done_ n_r2_B && done_ n_r3_B && done_ b_n50 && [[ $(ls "$R/eval_expN_z_r3" | grep -c "^T") == 10 ]]'
    ok "zero noise everywhere but B" zero_everywhere
    ok "final3 statistics print" '( cd "$REAL_DIAG" && HOME="$SB/home" python verdict_r3.py final3 n | grep -q "std over the three runs" )'
    ok "both lanes finished, nothing in FAILED but the retried step" 'grep -c "lane r3 . finished" "$CH2/chain.log" | grep -qx 2 && [[ $(wc -l < "$CH2/FAILED") == 1 ]]'
    finish A
}
scenario_B() {
    setup B; echo "scenario B: trial fails with both directions, C out: no training; H supported and passes the gate"
    printf '90 5\n-90 6\n' > "$CTL/try"; h_verdict "SUPPORT (count rule)"
    succ eval_expH_sel4_z T2 48 T3 36 T7 45 T10 41; succ eval_expH_rest6_z T1 49 T4 45 T5 45 T6 50 T8 49 T9 42      # 170 + 280 = 450 vs 433
    lane n; lane z; sleep 2; c_verdict "-> C stays out of the round-2 final model"
    wait_lanes 240
    ok "no angle, no build, no training" '[[ ! -e "$CH2/n_close" ]] && ! grep -q build "$CTL/n_exp.log" && [[ ! -e "$R/expN_t3fix" ]] && grep -q "nothing to train" "$CH2/n_out"'
    ok "trial failure recorded as rc=4, lane went on" 'grep -q "n_collect rc=4" "$CH2/FAILED" && grep -q "N is not run" "$CH2/chain.log"'
    ok "H gate PASS and H's six tasks evaluated" '[[ "$(cat "$CH2/hz_gate.result")" == PASS ]] && [[ $(ls "$R/eval_expH_rest6_z" | grep -c "^T") == 6 ]]'
    ok "rule chose h" '[[ "$(cat "$CH2/final3.rule")" == h ]]'
    ok "runs 2 and 3 of h with the H model" 'done_ h_r3_A && done_ h_r3_B && grep -q "^eval_expHz_r2 T1 noise-zero expH_state" "$CTL/evals.log"'
    ok "zero noise everywhere but B" zero_everywhere
    finish B
}
scenario_C() {
    setup C; echo "scenario C: training dies once; N not supported; H not supported; final3.go overrides the rule"
    echo "90 8" > "$CTL/try"; echo 1 > "$CTL/train_fail"; h_verdict "NOT SUPPORTED (below +11)"
    succ eval_expN_z_r1 T2 45 T3 36 T7 45 T10 40
    MOCK_EVAL_SLEEP=1.5; lane n; lane z; unset MOCK_EVAL_SLEEP; sleep 2; c_verdict "-> C stays out of the round-2 final model"
    wait_log "done  choose" 200 && echo e > "$CH2/final3.go"
    wait_lanes 400
    ok "first training failed, folder set aside, second one done" '[[ -f "$CH2/n_train.failed" ]] && done_ n_train2 && ls "$R" | grep -q "expN_t3fix_dead_" && grep -q "R3_N=1 R3_C=0" "$CH2/n_ready"'
    ok "N verdict NOT, N's six tasks not evaluated" '[[ "$(cat "$CH2/n_verdict.result")" == NOT ]] && [[ $(ls "$R/eval_expN_z_r1" | grep -c "^T") == 4 ]] && no_ n_r1_X2 && no_ n_r1_Y2'
    ok "no H + zero noise evaluation" '[[ ! -e "$R/eval_expH_sel4_z" ]]'
    ok "rule chose ez" '[[ "$(cat "$CH2/final3.rule")" == ez ]]'
    ok "the provisional run started with ez, then both lanes followed final3.go = e" 'done_ ez_r2_A && done_ e_r2_A && done_ e_r3_A && done_ e_r2_B && done_ e_r3_B && no_ ez_r3_A && grep -q "final choice changed from ez to e" "$CH2/chain.log"'
    ok "E's own runs 2 and 3 keep the start noise; everything else zero noise" 'grep -q "^eval_expE_r2 T1 noise-on" "$CTL/evals.log" && zero_everywhere'
    finish C
}
scenario_D() {
    setup D; echo "scenario D: trial fails, C in: E + C is trained; an evaluation dies twice, the lane stops and is started again"
    printf '90 3\n-90 7\n' > "$CTL/try"; h_verdict "NOT SUPPORTED (below +11)"
    succ eval_expN_z_r1 T2 44 T3 27 T7 45 T10 40 T1 49 T4 50 T5 45 T6 50 T8 49 T9 41        # 156 + 284 = 440 vs 433
    echo "eval_expN_z_r1 T9 2" > "$CTL/die"
    lane n; lane z; sleep 2; c_verdict "-> C GOES INTO the round-2 final model"
    wait_log "lane r3 n STOPPED" 200
    ok "lane n stopped after the second death; lane z waits" 'grep -q "n_r1_X2 failed twice" "$CH2/chain.log" && pgrep -f "$SB/repo/vla_lab/exp/r3_chain.sh z" > /dev/null && no_ choose'
    lane n
    wait_lanes 300
    ok "built with N=0 C=1, no selection verdict" 'grep -q "build N=0 C=1" "$CTL/n_exp.log" && [[ "$(cat "$CH2/n_verdict.result")" == NOGATE ]] && no_ n_verdict'
    ok "after the restart the ten tasks are complete and done steps were skipped" '[[ $(ls "$R/eval_expN_z_r1" | grep -c "^T") == 10 ]] && grep -q "skip  n_r1_X1" "$CH2/chain.log" && [[ $(tasks_of "eval_expN_z_r1 T2") == 1 ]]'
    ok "rule chose n (440 vs 433)" '[[ "$(cat "$CH2/final3.rule")" == n ]] && done_ n_r3_A && done_ n_r3_B'
    finish D
}
scenario_E() {
    setup E; echo "scenario E: the one-pose check fails, the lane stops; n_skip + restart; no C verdict by the deadline"
    echo "90 10" > "$CTL/try"; echo fail > "$CTL/checkt3"; h_verdict "NOT SUPPORTED (below +11)"
    ( cd "$SB/repo" && menv "$SB/repo/vla_lab/exp/r3_chain.sh" watch 1 ) > "$SB/watch.out" 2>&1 &
    sleep 2; lane n; lane z
    wait_log "lane r3 n STOPPED" 120
    ok "lane n stopped at the check, nothing built" 'grep -q "do not hold one wrist pose" "$CH2/chain.log" && ! grep -q build "$CTL/n_exp.log"'
    sleep 3
    ok "watch returned at the first watched step and showed its log" 'grep -q "n_collect.done" "$SB/watch.out" && grep -q "n_collect.log" "$SB/watch.out" && grep -q "== first runs" "$SB/watch.out"'
    ( cd "$SB/repo" && menv timeout 20 "$SB/repo/vla_lab/exp/r3_chain.sh" status ) > "$SB/status.out" 2>&1
    ok "status reports the failed check" 'grep -q "failed markers: n_checkt3.failed" "$SB/status.out"'
    touch "$CH2/n_skip"; MOCK_CUT_C="2020-01-01"; lane n; unset MOCK_CUT_C
    wait_lanes 240
    ok "went on without N and without C (deadline passed)" 'grep -q "n_skip is set" "$CH2/chain.log" && grep -q "no C verdict by" "$CH2/chain.log" && grep -q "nothing to train" "$CH2/n_out"'
    ok "rule chose ez, its runs 2 and 3 done" '[[ "$(cat "$CH2/final3.rule")" == ez ]] && done_ ez_r3_A && done_ ez_r3_B && done_ b_n50'
    finish E
}

command -v python > /dev/null || { echo "python not found (conda activate vla-lab)"; exit 2; }
echo "sandbox: $SB_ROOT"
for S in A B C D E; do
    if [[ "$WHICH" == all || "$WHICH" == "$S" ]]; then "scenario_$S"; fi
done
if (( FAILS == 0 )); then echo "PASS r3_mock ($WHICH)"; else echo "FAILED checks: $FAILS (sandbox kept: $SB_ROOT)"; exit 1; fi
