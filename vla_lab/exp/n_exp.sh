#!/usr/bin/env bash
# Experiment N (plan addendum R3, section 3): T3 demonstrations with the hand's closing axis fixed in the robot
# frame instead of aligned with the ketchup bottle (oracle.T3_CLOSE, collect_oracle.py --t3-close). Same seeds 0..
# as the baseline; the other nine tasks, the fovea input and every training setting are experiment E's.
#   GPU=1 ./vla_lab/exp/n_exp.sh trycollect   # trial (seeds 0-9, at least 8 saved; +90 deg, else -90 deg, else exit 4)
#                                             # and, in the same folder, on to 50 demonstrations (about 2 h in all).
#                                             # The queue wraps this in ONE vram_monitor process (one heavy place).
#   ./vla_lab/exp/n_exp.sh c4                 # four-image conversion + validation -> $EXP_DATA/N4/T3/oracle (about 25 min, no GPU)
#   ./vla_lab/exp/n_exp.sh checkt3            # wrist joint at the close: one mode (sd <= 10 deg, all within 25 deg of the median)
#   ./vla_lab/exp/n_exp.sh build N=1 C=0      # merge: E's ten tasks with T3 from N (N=1) and T4 from C (C=1) -> $EXP_DATA/N/merged
#   ./vla_lab/exp/n_exp.sh check              # the merged set: 500 episodes, 50 per task, 16-D state, four image streams
# Training: r3_train.sh N. The chosen angle is kept in $RUNS/chain_r2/n_close.
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
chk() { PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" python vla_lab/exp/r3_checks.py "$@"; }
saved_n() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['saved'])" "$1/oracle_summary.json"; }
collect() {   # collect <angle> <demonstrations> [collector arguments]: resumes in $N_DATA/close_<angle>/T3
    local A="$1" N="$2"; shift 2
    mkdir -p "$N_DATA/close_$A/T3"
    ./vla_lab/collect_oracle.sh --task T3 --num-demos "$N" --seed-start 0 --t3-close "$A" \
        --output "$N_DATA/close_$A/T3/oracle" "$@" 2>&1 | tee -a "$N_DATA/close_$A/T3/collect.log"
}
case "${1:-}" in
    trycollect)
        mkdir -p "$CH2" "$N_DATA"
        FREE=$(df -BG --output=avail "$EXP_DATA" | tail -1 | tr -dc '0-9')
        (( FREE >= 40 )) || { echo "only $FREE GB free under $EXP_DATA; the T3 raw frames need about 15 GB per direction (40 GB asked for)"; exit 3; }
        A=""
        if [[ -s "$CH2/n_close" ]]; then A="$(tr -d '[:space:]' < "$CH2/n_close")"; echo "closing angle $A deg was chosen by an earlier run"
        else
            for C in "$N_CLOSE_FIRST" "$N_CLOSE_SECOND"; do
                collect "$C" "$N_TRY" --max-attempts "$N_TRY"
                S=$(saved_n "$N_DATA/close_$C/T3/oracle_raw")
                echo "N TRY close $C deg: $S of $N_TRY saved (pass: at least $N_TRY_PASS)"
                if (( S >= N_TRY_PASS )); then A="$C"; break; fi
            done
            [[ -n "$A" ]] || { echo "N TRY FAILED with $N_CLOSE_FIRST and with $N_CLOSE_SECOND deg: N is not run (plan R3 section 3)"; exit 4; }
            echo "$A" > "$CH2/n_close"
        fi
        collect "$A" 50
        S=$(saved_n "$N_DATA/close_$A/T3/oracle_raw")
        python -c "import json,sys; s=json.load(open(sys.argv[1])); print('N COLLECTED close', sys.argv[2], 'deg:', {k: s[k] for k in ('attempts','saved','seeds','failures_by_stage')})" \
            "$N_DATA/close_$A/T3/oracle_raw/oracle_summary.json" "$A"
        (( S == 50 )) ;;
    c4)
        A="$(tr -d '[:space:]' < "$CH2/n_close")"
        [[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
        [[ ! -e "$N4" ]] || { echo "$N4 이 이미 있습니다. 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        mkdir -p "$(dirname "$N4")"
        ./export_dataset.sh --output "$N4" --raw-root "$N_DATA/close_$A/T3/oracle_raw" --log-dir "$(dirname "$N4")/export_logs" \
            --format rby1 --fovea-windows "$WIN" --validate 2>&1 | tee -a "$(dirname "$N4")/export.log" ;;
    checkt3)
        chk t3 "$N4" "$EXP_DATA/E/T3/oracle" --max-sd "$N_WRIST_SD" --max-dev "$N_WRIST_DEV" ;;
    build)
        shift; N=""; C=""
        for KV in "$@"; do case "$KV" in N=[01]) N="${KV#N=}" ;; C=[01]) C="${KV#C=}" ;; *) echo "usage: n_exp.sh build N=0|1 C=0|1" >&2; exit 2 ;; esac; done
        [[ -n "$N" && -n "$C" ]] || { echo "usage: n_exp.sh build N=0|1 C=0|1" >&2; exit 2; }
        [[ "$N$C" != "00" ]] || { echo "N=0 C=0: nothing changes, no training (the candidates are the E and H models)." >&2; exit 2; }
        [[ ! -e "$N_DATA/recipe.env" && ! -e "$N_DATA/merged" ]] || { echo "$N_DATA 에 recipe.env 나 merged 가 이미 있습니다. 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        SRC=()
        for T in $ALL_TASKS; do
            if [[ "$T" == T3 && "$N" == 1 ]]; then SRC+=("$N4")
            elif [[ "$T" == T4 && "$C" == 1 ]]; then SRC+=("$EXP_DATA/C4/T4/oracle")
            else SRC+=("$EXP_DATA/E/$T/oracle"); fi
        done
        for D in "${SRC[@]}"; do [[ -f "$D/meta/info.json" ]] || { echo "$D 가 없습니다 (먼저 변환)." >&2; exit 2; }; done
        mkdir -p "$N_DATA"
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${SRC[@]}" \
            --output "$N_DATA/merged/RBY1-T1-T10-N" --repo-id local/RBY1-T1-T10-N
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$N_DATA/merged/RBY1-T1-T10-N" | tee "$N_DATA/merged/summary.txt"
        printf '%s\n' "${SRC[@]}" > "$N_DATA/inputs.txt"
        printf 'R3_N=%s\nR3_C=%s\nR3_CLOSE=%s\n' "$N" "$C" "$([[ "$N" == 1 ]] && tr -d '[:space:]' < "$CH2/n_close" || echo none)" > "$N_DATA/recipe.env"
        echo "N DATA built: N=$N C=$C -> $N_DATA/merged/RBY1-T1-T10-N" ;;
    check)
        source "$N_DATA/recipe.env"
        chk merged "$N_DATA/merged/RBY1-T1-T10-N" "$EXP_DATA/E" "$N_DATA/inputs.txt" ;;
    *) echo "usage: n_exp.sh trycollect | c4 | checkt3 | build N=0|1 C=0|1 | check" >&2; exit 2 ;;
esac
