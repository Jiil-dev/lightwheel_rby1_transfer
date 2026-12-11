#!/usr/bin/env bash
# Tests of plan addendum R2, wave 2b. Each prints what it measured and ends with "PASS <name>" or stops with an error.
# Pass criteria: experiment_plan_R2.md sections 7 and 12, experiment_runbook_R2.md section 3.
#   no simulator, no GPU:
#     ./vla_lab/exp/r2_test.sh verdict          # the verdict script reproduces A 115/200, E 135/200, C 118/250
#     ./vla_lab/exp/r2_test.sh readout          # after r2_build.sh readout: files, premise 1, number-format sensitivity <= 3 mm
#     ./vla_lab/exp/r2_test.sh hdata            # after r2_build.sh hdata: H data = E data + four numbers (ten tasks and the merged set)
#     ./vla_lab/exp/r2_test.sh count            # heavy processes the queue sees right now
#   (readout and hdata are also steps of the queue lane prep, right after the step they check)
#   no simulator, one light GPU process (about 3 GB for 1-2 minutes; wants 6 GB of free memory):
#     GPU=0 ./vla_lab/exp/r2_test.sh policy     # E model: the evaluator's new select_action call equals the old one; zero noise is deterministic
#     GPU=0 ./vla_lab/exp/r2_test.sh video T3   # readout from a dataset's video frame vs the raw frame (median <= 3 mm). Needed only
#                                               # for a final model with H and changed demonstrations (r2_build.sh final H=1 with L, G or C)
#   one heavy process each (GPU=0 or 1; needs a free place, at most two heavy processes in total):
#     GPU=1 ./vla_lab/exp/r2_test.sh h_train    # 60 training steps with the 20-D state: every process < 16 GB, s/step, files in the model folder
#     GPU=1 ./vla_lab/exp/r2_test.sh h_eval     # 2 episodes each of T3, T10, T4 with that test model through the round-2 evaluator
#     GPU=1 ./vla_lab/exp/r2_test.sh e_eval     # E model, T2, 2 episodes x 3: default (same as the old evaluator within the run-to-run
#                                               # spread), --noise zero, and zero noise switched on by eval_options.json in the model folder
#   G's trial collection (g_exp.sh try, 0.04 m then 0.03 m) is run by the queue lane s2 itself.
source "$(dirname -- "${BASH_SOURCE[0]}")/r2_env.sh"
TEST="${1:-}"; shift || true
EXP="$REPO/vla_lab/exp"
TD="$EXP_DATA/R2_test"             # scratch data of these tests (safe to delete afterwards)
chk() { PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" ./run_python.sh vla_lab/exp/r2_checks.py "$@"; }
peak() {   # largest per-process GPU memory (MiB) in a vram_monitor log; the log also holds the other running jobs
    python vla_lab/scripts/vram_monitor.py --summary "$1" | python -c "import ast, sys; print(max(ast.literal_eval(sys.stdin.read())['peak_mib_per_pid'].values()))"
}
fresh() { if [[ -e "$1" ]]; then rm -rf "${1:?}"; fi; }   # test outputs only (paths under $TD or $RUNS/test_*)
tiny_eval() {   # tiny_eval <model folder> <output folder> "<tasks>" [evaluator options]: 2 episodes per task, no video
    local model="$1" out="$2" tasks="$3"; shift 3
    fresh "$out"
    ./vla_lab/eval_smolvla_r2.sh --policy-path "$model" --output "$out" --tasks "$tasks" --episodes 2 --no-video "$@" 2>&1 | tee "$out.log"
}
case "$TEST" in
    verdict)
        ( cd "$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis" && python verdict_def.py selftest && python verdict_r2.py selftest ) ;;
    readout)
        chk readout "$READOUT" ;;
    hdata)
        for T in $ALL_TASKS; do chk hdata "$H_DATA/$T/oracle" "$EXP_DATA/E/$T/oracle" "$READOUT"; done
        chk merged "$H_DATA/merged/RBY1-T1-T10-H" "$EXP_DATA/E/merged/RBY1-T1-T10-E" ;;
    count)
        echo "heavy processes now: $("$EXP/r2_chain.sh" count)" ;;
    policy)
        export CUDA_VISIBLE_DEVICES="${GPU:-0}"
        chk policy "$E_MODEL" "$(ls -d "$BASE_DATA/T3/oracle_raw"/episode-* | head -1)" "$E_MODEL/fovea_windows.json" ;;
    video)
        T="${1:?task with an object (T1 T2 T3 T7 T8 T9 T10)}"
        export CUDA_VISIBLE_DEVICES="${GPU:-0}"
        mkdir -p "$TD"; fresh "$TD/video_$T"
        PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" ./run_python.sh vla_lab/scripts/add_state_readout.py \
            --input "$EXP_DATA/E/$T/oracle" --output "$TD/video_$T" --readout "$READOUT" --source loo --policy "$E_MODEL" --video-check 10 \
            2>&1 | tee "$TD/video_$T.log"
        MED=$(grep -oE "VIDEO CHECK .*median [0-9.]+" "$TD/video_$T.log" | grep -oE "[0-9.]+$" || true)
        [[ -n "$MED" ]] || { echo "FAIL: no VIDEO CHECK line in $TD/video_$T.log" >&2; exit 1; }
        echo "readout from the video frame vs the raw frame: median $MED mm (limit 3 mm)"
        python -c "import sys; sys.exit(0 if float(sys.argv[1]) <= 3.0 else 1)" "$MED" || { echo "FAIL: the video compression moves the readout by more than 3 mm" >&2; exit 1; } ;;
    h_train)
        fresh "$RUNS/test_$H_RUN"
        STEPS=60 GPU="${GPU:-1}" "$EXP/r2_train.sh" H --log_freq=10
        grep -E "PEAK torch|POLICY IMAGE INPUTS|VRAM cap" "$RUNS/train_test_$H_RUN.log" || true
        grep -oE "updt_s:[0-9.]+" "$RUNS/train_test_$H_RUN.log" | tail -3 || true
        P=$(peak "$RUNS/vram_train_test_$H_RUN.csv")
        echo "largest nvidia-smi process during the test: $P MiB (rule: every process below 16384)"
        (( P < 16000 )) || { echo "FAIL: VRAM $P MiB" >&2; exit 1; }
        M="$RUNS/test_$H_RUN/checkpoints/last/pretrained_model"
        [[ -f "$M/fovea_windows.json" && -f "$M/object_readout.npz" ]] || { echo "FAIL: windows file or readout not in $M" >&2; exit 1; }
        cmp "$M/object_readout.npz" "$READOUT/object_readout.npz" ;;
    h_eval)
        export CUDA_VISIBLE_DEVICES="${GPU:-1}"
        OUT="$RUNS/test_eval_expH"
        tiny_eval "$RUNS/test_$H_RUN/checkpoints/last/pretrained_model" "$OUT" "T3 T10 T4"
        grep -q "^POLICY .*; FOVEA window .*; OBJECT READOUT \['ketchup'\] -> state 20-D" "$OUT.log" || { echo "FAIL: T3 did not run with the object readout" >&2; exit 1; }
        grep -q "OBJECT READOUT \['alphabet_soup', 'tomato_sauce'\] -> state 20-D" "$OUT.log" || { echo "FAIL: T10 did not run with both objects" >&2; exit 1; }
        grep -q "OBJECT READOUT \[\] -> state 20-D" "$OUT.log" || { echo "FAIL: T4 did not run with the 20-D state" >&2; exit 1; }
        for T in T3 T10 T4; do chk h_eval "$OUT/$T" "$T"; done ;;
    e_eval)
        export CUDA_VISIBLE_DEVICES="${GPU:-1}"
        REF="$RUNS/eval_expE_sel4/T2"
        OUT="$RUNS/test_eval_expE_r2"
        tiny_eval "$E_MODEL" "$OUT" "T2"
        grep -q "^POLICY .*; FOVEA window" "$OUT.log" || { echo "FAIL: the fovea input was not switched on" >&2; exit 1; }
        ! grep -qE "OBJECT READOUT|NOISE zero" "$OUT.log" || { echo "FAIL: a round-2 input is on for the E model" >&2; exit 1; }
        chk e_eval "$OUT/T2" "$REF" seeded
        tiny_eval "$E_MODEL" "${OUT}_zero" "T2" --noise zero
        grep -q "^POLICY .*; NOISE zero" "${OUT}_zero.log" || { echo "FAIL: --noise zero was not switched on" >&2; exit 1; }
        chk e_eval "${OUT}_zero/T2" "$REF" zero
        # the way the final model switches it on: eval_options.json in the model folder (a folder of links to the E model + the file)
        M="$RUNS/test_model_Ez/pretrained_model"
        fresh "$RUNS/test_model_Ez"; mkdir -p "$M"
        for F in "$E_MODEL"/*; do ln -s "$(readlink -f "$F")" "$M/$(basename "$F")"; done
        echo '{"noise": "zero"}' > "$M/eval_options.json"
        tiny_eval "$M" "${OUT}_zfile" "T2"
        grep -q "^POLICY .*; NOISE zero" "${OUT}_zfile.log" || { echo "FAIL: eval_options.json did not switch zero noise on" >&2; exit 1; }
        chk e_eval "${OUT}_zfile/T2" "${OUT}_zero/T2" zero ;;
    *) echo "usage: r2_test.sh verdict|readout|hdata|count|policy|video <task>|h_train|h_eval|e_eval" >&2; exit 2 ;;
esac
echo "PASS $TEST ${1:-}"
