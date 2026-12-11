#!/usr/bin/env bash
# Tests of plan addendum DEF, wave 2a. Each prints what it measured and ends with "PASS <name>" or stops with an error.
# Pass criteria: plan section 2 (W2a) and experiment_runbook_DEF.md.
#   no simulator, no GPU:
#     ./vla_lab/exp/test_def.sh e_pixels          # export fovea == evaluator fovea, pixel for pixel (one demo per task)
#     ./vla_lab/exp/test_def.sh e_numbers         # after e_build.sh export: E datasets equal the baseline numbers
#     ./vla_lab/exp/test_def.sh verdict           # verdict script reproduces A = 115/200
#     ./vla_lab/exp/test_def.sh count             # heavy processes the queue sees right now
#   one heavy process each (GPU=0 or 1; needs a free place, at most two heavy processes in total):
#     GPU=1 ./vla_lab/exp/test_def.sh e_train     # 60 training steps with four images: nvidia-smi peak < 16 GB, s/step
#     GPU=1 ./vla_lab/exp/test_def.sh e_eval      # 2 episodes of T2 with that test model (fovea input) and 2 with the A model (no fovea)
#     GPU=0 ./vla_lab/exp/test_def.sh f_off       # collector with the new options off: T2 seed 0 identical to the baseline demo
#     GPU=0 ./vla_lab/exp/test_def.sh f_try T2    # small takeover collection (2 per kind) + checks + conversion (both versions) + validation
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
TEST="${1:-}"; shift || true
TD="$EXP_DATA/DEF_test"            # scratch data of these tests (safe to delete afterwards)
peak() {   # largest per-process GPU memory (MiB) in a vram_monitor log; the log also holds the other running jobs
    python vla_lab/scripts/vram_monitor.py --summary "$1" | python -c "import ast, sys; print(max(ast.literal_eval(sys.stdin.read())['peak_mib_per_pid'].values()))"
}
case "$TEST" in
    e_pixels)
        RAWS=()
        for T in $ALL_TASKS; do RAWS+=("$(ls -d "$BASE_DATA/$T/oracle_raw"/episode-* | head -1)"); done
        ./run_python.sh vla_lab/exp/def_checks.py e_pixels "$WIN" "${RAWS[@]}" ;;
    e_numbers)
        for T in $ALL_TASKS; do ./run_python.sh vla_lab/exp/def_checks.py e_numbers "$EXP_DATA/E/$T/oracle" "$BASE_DATA/$T/oracle"; done ;;
    verdict)
        ( cd "$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis" && python verdict_def.py selftest ) ;;
    count)
        echo "heavy processes now: $("$REPO/vla_lab/exp/def_chain.sh" count)" ;;
    e_train)
        rm -rf "$RUNS/test_expE_fovea"
        STEPS=60 GPU="${GPU:-1}" "$REPO/vla_lab/exp/train_def.sh" E --log_freq=10
        grep -E "PEAK torch|POLICY IMAGE INPUTS|VRAM cap" "$RUNS/train_test_expE_fovea.log"
        grep -oE "updt_s:[0-9.]+" "$RUNS/train_test_expE_fovea.log" | tail -3 || true
        P=$(peak "$RUNS/vram_train_test_expE_fovea.csv")
        echo "largest nvidia-smi process during the test: $P MiB (rule: every process below 16384)"
        (( P < 16000 )) || { echo "FAIL: VRAM $P MiB" >&2; exit 1; }
        [[ -f "$RUNS/test_expE_fovea/checkpoints/last/pretrained_model/fovea_windows.json" ]] || { echo "FAIL: windows file not in the model folder" >&2; exit 1; } ;;
    e_eval)
        export CUDA_VISIBLE_DEVICES="${GPU:-1}"
        rm -rf "$RUNS/test_eval_expE" "$RUNS/test_eval_expA"
        ./vla_lab/eval_smolvla.sh --policy-path "$RUNS/test_expE_fovea/checkpoints/last/pretrained_model" --output "$RUNS/test_eval_expE" \
            --tasks "T2" --episodes 2 --no-video 2>&1 | tee "$RUNS/test_eval_expE.log"
        grep -q "^POLICY .*; FOVEA window" "$RUNS/test_eval_expE.log" || { echo "FAIL: the fovea input was not switched on" >&2; exit 1; }
        ./vla_lab/eval_smolvla.sh --policy-path "$RUNS/$A_RUN/checkpoints/last/pretrained_model" --output "$RUNS/test_eval_expA" \
            --tasks "T2" --episodes 2 --no-video 2>&1 | tee "$RUNS/test_eval_expA.log"
        ! grep -q "FOVEA window" "$RUNS/test_eval_expA.log" || { echo "FAIL: fovea input on for a three-image model" >&2; exit 1; }
        [[ -f "$RUNS/test_eval_expE/T2/summary.json" && -f "$RUNS/test_eval_expA/T2/summary.json" ]] ;;
    f_off)
        rm -rf "$TD/off"; mkdir -p "$TD/off"
        export CUDA_VISIBLE_DEVICES="${GPU:-0}"
        ./vla_lab/collect_oracle.sh --task T2 --num-demos 1 --seed-start 0 --output "$TD/off/oracle" 2>&1 | tee "$TD/off/collect.log"
        BASE_EP="$BASE_DATA/T2/oracle_raw/$(python -c "import json,sys; print(next(json.loads(l)['raw'] for l in open(sys.argv[1]) if json.loads(l)['seed'] == 0 and json.loads(l)['saved']))" "$BASE_DATA/T2/oracle_raw/oracle_attempts.jsonl")"
        ./run_python.sh vla_lab/exp/def_checks.py same_raw "$(ls -d "$TD/off/oracle_raw"/episode-* | head -1)" "$BASE_EP" ;;
    f_try)
        T="${1:?task (T2, T3, T7 or T10)}"
        rm -rf "$TD/F/$T" "$TD/F4/$T"; mkdir -p "$TD/F/$T"
        GPU="${GPU:-0}" EXP_DATA="$TD" "$REPO/vla_lab/exp/f_collect.sh" takeover "$T" --takeover-quota approach=2,miss=2,held=2 --max-attempts 40 \
            --video-all "$TD/F/$T/videos"
        ./run_python.sh vla_lab/exp/def_checks.py takeover "$TD/F/$T/takeover_raw"
        python - "$TD/F/$T/takeover_raw/oracle_summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1])); k = s["takeover_saved"]
print("saved by kind:", k, "| dropped:", s["takeover_dropped"], "| oracle failures:", {a: b for a, b in s["failures_by_stage"].items() if a not in s["takeover_dropped"]})
sys.exit(0 if all(k[x] == 2 for x in ("approach", "miss", "held")) else 1)
PY
        EXP_DATA="$TD" "$REPO/vla_lab/exp/f_build.sh" export3 F "$T"
        EXP_DATA="$TD" "$REPO/vla_lab/exp/f_build.sh" export4 F "$T"
        echo "frames to look at (10 steps before and at each takeover): $TD/F/$T/takeover_frames ; videos: $TD/F/$T/videos" ;;
    *) echo "usage: test_def.sh e_pixels|e_numbers|verdict|count|e_train|e_eval|f_off|f_try <task>" >&2; exit 2 ;;
esac
echo "PASS $TEST ${1:-}"
