#!/usr/bin/env bash
# Stages 1-3 of the A/B/C schedule (experiment_runbook_ABC.md section 7) without waiting for a person.
#   GPU 0 : A training (100k steps) -> A probe -> C training (once the C dataset is merged)
#   GPU 1 : C collection -> B collection, one task after another -> B training (once B is merged) -> B probe
#   CPU   : converts and validates each new task right after its collection; merges B when all seven are in
#   then  : A evaluation (half A on GPU 0, half B on GPU 1) -> report -> comparison with the baseline;
#           all 500 episodes, or only the 5-task subset when the probe shows no change (plan section 4)
# Memory (31 GB): one training + one simulator + one conversion, or two trainings, or two simulators.
# Collectors and conversions get out-of-memory score 500, so the kernel stops them before a training.
# A failed step is recorded and the steps that do not need it go on (a B failure never stops A).
#
# Launch (own systemd scope and tmux socket, so it survives this terminal and an OOM kill elsewhere):
#   systemd-run --user --scope --quiet -- tmux -L abc new-session -d -s abc \
#       "bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate vla-lab && ./vla_lab/exp/run_stages_1to3.sh'"
#   tmux -L abc attach -t abc          # look at it (detach: Ctrl+b d)
# Progress: $RUNS/chain_abc/chain.log; each step's output: $RUNS/chain_abc/<step>.log;
# markers <step>.done / <step>.failed; failed or skipped steps are listed in $RUNS/chain_abc/FAILED;
# memory and disk every minute in $RUNS/chain_abc/mem.log. Running it again skips the steps that are done.
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
set +e +o pipefail
EXP="${EXP_SCRIPTS:-$REPO/vla_lab/exp}"
DIAG="${DIAG:-$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis}"
CH="$RUNS/chain_abc"
POLL="${POLL:-30}"                       # seconds between checks while waiting
MEM_NEED_GB="${MEM_NEED_GB:-3}"          # a conversion (1.3 GB) starts only with this much memory available
PRUNE_BELOW_GB="${PRUNE_BELOW_GB:-60}"   # below this free disk, frames of validated new B tasks are deleted
B_ORDER="T1 T2 T3 T8 T10 T7 T9"         # same order as b_collect.sh all
mkdir -p "$CH"
rm -f "$CH"/*.failed

log() { echo "$(date '+%F %T') $*" >> "$CH/chain.log"; }
expendable() { choom -n 500 -- "$@"; }
step() {   # step <name> <command ...>
    local n="$1"; shift
    if [[ -f "$CH/$n.done" ]]; then log "skip  $n (already done)"; return 0; fi
    log "start $n"
    "$@" >> "$CH/$n.log" 2>&1
    local rc=$?
    if [[ $rc -eq 0 ]]; then touch "$CH/$n.done"; log "done  $n"
    else touch "$CH/$n.failed"; echo "$(date '+%F %T') $n rc=$rc" >> "$CH/FAILED"; log "FAIL  $n (rc=$rc)"; fi
    return $rc
}
skip() { touch "$CH/$1.failed"; echo "$(date '+%F %T') $1 skipped: $2" >> "$CH/FAILED"; log "SKIP  $1 ($2)"; }
waitfor() { until [[ -f "$CH/$1.done" || -f "$CH/$1.failed" ]]; do sleep "$POLL"; done; [[ -f "$CH/$1.done" ]]; }
memwait() { while (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) < MEM_NEED_GB )); do sleep "$POLL"; done; }
free_gb() { df -BG --output=avail "$EXP_DATA" | tail -1 | tr -dc 0-9; }

collected() {   # <B|C> <task>: the collector saved 50 demonstrations
    python - "$EXP_DATA/$1/$2/oracle_raw/oracle_summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("collected:", {k: s[k] for k in ("task", "attempts", "saved", "failures_by_stage")})
sys.exit(0 if s["saved"] == 50 else 1)
PY
}
validated() {   # <B|C> <task>: the conversion matches the raw data exactly (same test as prune_raw.sh)
    python - "$EXP_DATA/$1/$2/validation.json" "$EXP_DATA/$1/$2/oracle_raw" <<'PY'
import json, sys
from pathlib import Path
v = json.loads(Path(sys.argv[1]).read_text())
saved = sum(1 for l in (Path(sys.argv[2]) / "oracle_attempts.jsonl").read_text().splitlines() if json.loads(l)["saved"])
ok = v["numeric_arrays_exact_to_raw"] and v["all_video_frame_counts_match"] and v["episodes"] == saved
print("validated:", ok, "episodes", v["episodes"], "saved", saved)
sys.exit(0 if ok else 1)
PY
}
ccollect() { expendable "$EXP/c_collect.sh" && collected C T4; }
bcollect() { expendable "$EXP/b_collect.sh" "$1" && collected B "$1"; }
cbuild()   { expendable "$EXP/c_build.sh" && validated C T4; }
bexport()  { expendable "$EXP/b_build.sh" export "$1" && validated B "$1"; }
aprobe() (
    cd "$DIAG" || exit 1
    PROBE_RUN="$RUNS/expA_steps100k/checkpoints" PROBE_TAG=A_ HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
        python probe.py 025000,050000,075000,100000 c0 || exit 1
    python probe_trend.py base25k=probe_last_full.pkl A25k=probe_A_025000_c0.pkl A50k=probe_A_050000_c0.pkl \
        A75k=probe_A_075000_c0.pkl A100k=probe_A_100000_c0.pkl
)
ascope() {   # plan rule: no change in the probe (e > 2.0 cm and sx, sy within baseline +-0.05) -> subset evaluation
    python - "$CH/a_probe.log" "$CH/a_eval_scope" <<'PY'
import re, sys
line = [l for l in open(sys.argv[1]) if l.startswith("mean (excl. T7)")][-1]
sx, sy, e = map(float, re.findall(r"sx ([+-][\d.]+) sy ([+-][\d.]+) e ([\d.]+)cm", line)[-1])
scope = "subset" if (e > 2.0 and abs(sx - 0.53) <= 0.05 and abs(sy - 0.44) <= 0.05) else "full"
print(f"A100k: sx {sx:+.2f} sy {sy:+.2f} e {e:.1f}cm (baseline sx +0.53 sy +0.44 e 2.1cm) -> {scope} evaluation")
open(sys.argv[2], "w").write(scope)
PY
}
bprobe() (
    cd "$DIAG" || exit 1
    PROBE_RUN="$RUNS/expB_offset/checkpoints" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 \
        python probe_offset.py "$EXP_DATA/B_probe/T1/oracle_raw" left
)
make_room() {   # free disk: delete the frames of validated B tasks, oldest first, while the disk is short
    local T
    for T in $B_ORDER; do
        (( $(free_gb) >= PRUNE_BELOW_GB )) && return 0
        [[ -f "$CH/b_export_$T.done" && ! -f "$CH/pruned_B_$T" ]] || continue
        if "$EXP/prune_raw.sh" B "$T" --yes >> "$CH/prune.log" 2>&1; then
            touch "$CH/pruned_B_$T"; log "pruned frames of B $T (free disk now $(free_gb) GB)"
        fi
    done
}

gpu0() {
    step a_train env GPU=0 "$EXP/a_train.sh"
    if [[ -f "$CH/a_train.done" ]]; then step a_probe aprobe; else skip a_probe "A training failed"; fi
    if [[ -f "$CH/a_probe.done" ]]; then step a_scope ascope; fi
    if waitfor c_build; then step c_train env GPU=0 "$EXP/train_exp.sh" C; else skip c_train "C dataset not ready"; fi
}
gpu1() {
    export CUDA_VISIBLE_DEVICES=1
    step c_collect ccollect
    for T in $B_ORDER; do step "b_collect_$T" bcollect "$T"; done
    unset CUDA_VISIBLE_DEVICES
    if waitfor b_merge; then step b_train env GPU=1 "$EXP/train_exp.sh" B; else skip b_train "B dataset not ready"; fi
    if [[ -f "$CH/b_train.done" ]]; then step b_probe bprobe; else skip b_probe "B training failed"; fi
}
cpu() {
    if waitfor c_collect; then memwait; step c_build cbuild; else skip c_build "C collection failed"; fi
    local T ok=1
    for T in $B_ORDER; do
        if waitfor "b_collect_$T"; then memwait; step "b_export_$T" bexport "$T" || ok=0; make_room
        else skip "b_export_$T" "collection failed"; ok=0; fi
    done
    if (( ok )); then memwait; step b_merge expendable "$EXP/b_build.sh" merge; else skip b_merge "a B task is missing"; fi
}
memlog() {
    while :; do
        echo "$(date '+%F %T') avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)MB" \
             "swapfree=$(awk '/SwapFree/ {print int($2/1024)}' /proc/meminfo)MB disk_free=$(free_gb)GB" >> "$CH/mem.log"
        sleep 60
    done
}

log "chain start (stages 1-3), branch $(git -C "$REPO" branch --show-current) @ $(git -C "$REPO" rev-parse --short HEAD)"
memlog & MEMLOG=$!
trap 'kill $MEMLOG 2>/dev/null' EXIT
gpu0 & P0=$!
gpu1 & P1=$!
cpu & P2=$!
wait $P0 $P1 $P2
touch "$CH/stage2.done"; log "stages 1-2 finished"

if [[ -f "$CH/a_train.done" ]]; then
    # full 500 episodes unless the probe showed no change (plan section 4); without a probe result: full
    SCOPE=full; [[ -f "$CH/a_scope.done" ]] && SCOPE="$(cat "$CH/a_eval_scope")"
    if [[ "$SCOPE" == subset ]]; then NAME=eval_expA_sub; TA=(--tasks "T10 T8"); TB=(--tasks "T1 T2 T3")
    else NAME=eval_expA; TA=(); TB=(); fi
    log "A evaluation: $SCOPE -> $RUNS/$NAME"
    step eval_A_halfA "$EXP/eval_half.sh" A expA_steps100k "$NAME" "${TA[@]}" & E1=$!
    step eval_A_halfB "$EXP/eval_half.sh" B expA_steps100k "$NAME" "${TB[@]}" & E2=$!
    wait $E1 $E2
    if [[ -f "$CH/eval_A_halfA.done" && -f "$CH/eval_A_halfB.done" ]]; then
        step report_A "$EXP/report.sh" "$NAME"
        step compare_A bash -c "cd '$DIAG' && python compare_evals.py '$NAME'"
    else
        skip report_A "evaluation incomplete"
    fi
else
    skip eval_A "A training failed"
fi
touch "$CH/stage3.done"; log "stage 3 finished"
