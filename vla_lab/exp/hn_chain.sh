#!/usr/bin/env bash
# Experiment HN (plan change 13): the queue. One model with H's state input and N's demonstrations, run AFTER the main
# plan (r3_chain.sh): its lanes wait until runs 2 and 3 of the main plan's final model are done. Same rules as
# r3_chain.sh, whose helper functions this file uses (it is sourced in its harmless "count" mode): tmux socket "def",
# at most two heavy processes, markers and chain.log in $RUNS/chain_r2. Every evaluation runs with --noise zero.
#
#   ./vla_lab/exp/hn_chain.sh a        # GPU 1: (H and N both supported, main plan done) data + check -> training (once more if it dies)
#                                      #        -> HN run 1: T2 T3 -> gate against the final model -> (pass) T9 T6
#                                      #        -> adoption by the rule (hn_adopt.rule) -> (adopt) runs 2 and 3, half A
#   ./vla_lab/exp/hn_chain.sh b        # GPU 0: waits for the training -> HN run 1: T7 T10 -> (pass) T1 T4 T5 T8 -> (adopt) runs 2 and 3, half B
#   ./vla_lab/exp/hn_chain.sh watch [hours]   # as r3_chain.sh watch, for the HN steps
#   ./vla_lab/exp/hn_chain.sh status
# HN_NOWAIT=1 starts without waiting for the main plan's last runs (the lanes then compete with them for the two places).
#
# Files in $RUNS/chain_r2:
#   hn_ready | hn_out   the trained model exists | there is none (reason inside)
#   hn_gate.result      PASS | NOT (verdict_hn.py gate)
#   hn_adopt.rule       ADOPT | KEEP: the rule (verdict_hn.py adopt); runs 2 and 3 start with ADOPT
#   hn_adopt.go         the same, written after the researcher's decision: it overrides hn_adopt.rule (KEEP stops further runs)
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_chain.sh" count > /dev/null      # helper functions only: log, step, heavy, ev, choice, status, watch, ...

verdict_hn() ( cd "$DIAG" && python verdict_hn.py "$@" )
hn_wanted() {   # the count rules of both factors
    grep -qx SUPPORT "$CH2/n_verdict.result" 2>/dev/null && [[ ! -f "$CH2/n_cut" ]] && have h_verdict2 && grep -q -- "-> SUPPORT" "$CH2/h_verdict2.log"
}
main_done() {   # the main plan's last evaluations: runs 2 and 3 of its final model, both halves
    [[ -s "$CH2/final3.go" || -s "$CH2/final3.rule" ]] || return 1
    local c; c="$(choice)"; have "${c}_r3_A" && have "${c}_r3_B"
}
hn_go() { grep -qx PASS "$CH2/hn_gate.result" 2>/dev/null; }
hn_decision() { if [[ -s "$CH2/hn_adopt.go" ]]; then tr -d '[:space:]' < "$CH2/hn_adopt.go"; else tr -d '[:space:]' < "$CH2/hn_adopt.rule"; fi; }
hn_build_run() {   # one monitor process: the readout of five start frames (GPU, a minute) and the merge
    ( set -o pipefail
      scoped python "$MON" --out "$RUNS/vram_build_HN_$(date +%m%d_%H%M%S).csv" -- env GPU=1 "$EXP/hn_exp.sh" build )
}
train_hn() {   # as N's training: if it dies, its folder is set aside and it starts once more from the beginning
    if have hn_train || have hn_train2; then return 0; fi
    if [[ ! -f "$CH2/hn_train.failed" ]]; then heavy hn_train env GPU=1 "$EXP/hn_train.sh" && return 0; fi
    if [[ -f "$CH2/hn_train2.failed" ]]; then log "HN training failed twice: no model"; return 1; fi
    if [[ -e "$RUNS/$HN_RUN" ]]; then mv "$RUNS/$HN_RUN" "$RUNS/${HN_RUN}_dead_$(date +%m%d_%H%M%S)"; fi
    log "HN training failed once: one more try from the start"
    heavy hn_train2 env GPU=1 "$EXP/hn_train.sh"
}
hn_final_runs() {   # hn_final_runs <gpu> <half tag> "<tasks>": runs 2 and 3 of HN while the decision is ADOPT
    local gpu="$1" tag="$2" tasks="$3" R
    until [[ -s "$CH2/hn_adopt.go" || -s "$CH2/hn_adopt.rule" ]]; do sleep "$POLL"; done
    for R in 2 3; do
        if [[ "$(hn_decision)" != ADOPT ]]; then log "lane hn: decision $(hn_decision): no further HN runs ($tag)"; return 0; fi
        ev "hn_r${R}_$tag" "$gpu" "$HN_RUN" "eval_expHN_z_r$R" "$tag" "$tasks" --noise zero || return 1
    done
}

lane_a() {   # GPU 1
    if [[ -f "$CH2/hn_ready" || -f "$CH2/hn_out" ]]; then log "lane hn a: data and training were settled by an earlier run ($(cat "$CH2/hn_ready" "$CH2/hn_out" 2>/dev/null | head -1))"
    else
        if [[ "${HN_NOWAIT:-0}" != 1 ]]; then until main_done; do sleep "$POLL"; done; fi
        if ! hn_wanted; then
            echo "H and N are not both supported by their count rules: HN is not run" > "$CH2/hn_out"; log "lane hn a: HN is not run (it needs the support of both H and N)"; return 0
        fi
        if [[ -f "$HN_DATA/recipe.env" ]]; then log "lane hn a: the HN data were built earlier"
        else heavy hn_build hn_build_run || { log "lane hn a stopped: the HN data could not be built (hn_build.log)"; return 1; }; fi
        step hn_check "$EXP/hn_exp.sh" check || { log "lane hn a stopped: the merged HN set failed its check (hn_check.log)"; return 1; }
        if train_hn; then tr '\n' ' ' < "$HN_DATA/recipe.env" > "$CH2/hn_ready"
        else echo "the HN training failed twice" > "$CH2/hn_out"; log "lane hn a: no HN model"; return 0; fi
    fi
    [[ -f "$CH2/hn_ready" ]] || return 0
    ev hn_r1_X1 1 "$HN_RUN" eval_expHN_z_r1 X "$N_SEL_X" --noise zero || return 1
    until have hn_r1_Y1; do sleep "$POLL"; done
    step hn_gate verdict_hn gate "$(choice)" "$CH2/hn_gate.result" || { log "lane hn a stopped: the HN gate could not be computed"; return 1; }
    if hn_go; then
        ev hn_r1_X2 1 "$HN_RUN" eval_expHN_z_r1 X "$N_REST_X" --noise zero || return 1
        until have hn_run1; do sleep "$POLL"; done
        step hn_adopt verdict_hn adopt "$(choice)" "$CH2/hn_adopt.rule" || { log "lane hn a stopped: the adoption rule could not be computed"; return 1; }
    else
        [[ -s "$CH2/hn_adopt.rule" ]] || echo KEEP > "$CH2/hn_adopt.rule"
        log "lane hn a: HN is below the final model on the selection tasks: the final model stays"
    fi
    hn_final_runs 1 A "$HALF_A"
}
lane_b() {   # GPU 0
    until [[ -f "$CH2/hn_ready" || -f "$CH2/hn_out" ]]; do sleep "$POLL"; done
    [[ -f "$CH2/hn_ready" ]] || { log "lane hn b: there is no HN model"; return 0; }
    ev hn_r1_Y1 0 "$HN_RUN" eval_expHN_z_r1 Y "$N_SEL_Y" --noise zero || return 1
    until [[ -s "$CH2/hn_gate.result" ]]; do sleep "$POLL"; done
    if hn_go; then ev hn_r1_Y2 0 "$HN_RUN" eval_expHN_z_r1 Y "$N_REST_Y" --noise zero || return 1; fi
    step hn_run1 true
    hn_final_runs 0 B "$HALF_B"
}

HN_FILES="hn_ready hn_out hn_gate.result hn_adopt.rule hn_adopt.go"
WATCH_DONE='^hn_build\.|^hn_check\.|^hn_train2?\.|^hn_gate\.|^hn_adopt\.|^hn_run1\.|^hn_r3_[AB]\.'
snapshot() {
    ( cd "$CH2" && { ls | grep -E '\.done$' | grep -E "$WATCH_DONE"; ls | grep -E '\.failed$'; ls $HN_FILES 2>/dev/null; } | sort | tr '\n' ' ' )
    echo "| FAILED $(wc -l < "$CH2/FAILED" 2>/dev/null || echo 0) | lanes $(tmux -L def ls -F '#S' 2>/dev/null | grep -E '^hn' | sort | tr '\n' ' ')"
}
r3_status="$(declare -f status)"; eval "r3_${r3_status}"
status() {
    r3_status "$@"
    echo "== HN files"
    for f in $HN_FILES; do [[ -e "$CH2/$f" ]] && echo "   $f: $(head -c 200 "$CH2/$f" | tr '\n' ' ')"; done
    ( cd "$DIAG" && python verdict_hn.py status ) 2>&1 | sed 's/^/   /'
}

case "${1:-}" in
    a|b)
        log "lane hn $1 start, branch $(git -C "$REPO" branch --show-current 2>/dev/null) @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
        "lane_$1"; RC=$?; log "lane hn $1 $([[ $RC == 0 ]] && echo finished || echo "STOPPED (rc=$RC)")" ;;
    watch) watch "${2:-}" ;;
    status) status ;;
    *) echo "usage: hn_chain.sh a|b|watch [hours]|status" >&2; exit 2 ;;
esac
