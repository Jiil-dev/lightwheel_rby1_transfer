#!/usr/bin/env bash
# Spare experiment G (plan addendum DEF revision 1, section 8): T9 demonstrations whose last drawer push aims
# G_PUSH = 0.04 m past the closed position instead of 0.012 m (same idea as experiment C for T4). Same seeds 0..
# as the baseline; the other nine tasks, the 25,000 training steps and all settings are the baseline's.
#   GPU=1 ./vla_lab/exp/g_exp.sh try        # 5 demonstrations into the test folder: must end with 5 saved, no self contact
#   GPU=1 G_PUSH=0.03 ./vla_lab/exp/g_exp.sh try   # fallback value if 0.04 fails (plan: then 0.03, else no G)
#   GPU=1 ./vla_lab/exp/g_exp.sh collect    # 50 demonstrations -> $EXP_DATA/G/T9/oracle   (about 2.5 h)
#   ./vla_lab/exp/g_exp.sh build            # convert + validate, merge with the nine baseline tasks, four-image conversion for the final model
#   GPU=1 ./vla_lab/exp/g_exp.sh train      # -> $RUNS/expG_t9push   (about 1 h 50 min)
# Evaluation (T9 once) and the verdict are steps of the queue lane g (def_chain.sh).
# If the fallback value is used, export G_PUSH=0.03 for collect as well and note it in the runbook.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
saved() {   # saved <raw root> <n>
    python - "$1/oracle_summary.json" "$2" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("collected:", {k: s[k] for k in ("task", "attempts", "saved", "failures_by_stage")})
sys.exit(0 if s["saved"] == int(sys.argv[2]) else 1)
PY
}
case "${1:-}" in
    try)
        TD="$EXP_DATA/DEF_test/G/T9"; rm -rf "$TD"; mkdir -p "$TD"
        scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_collect_G_try.csv" -- \
            ./vla_lab/collect_oracle.sh --task T9 --num-demos 5 --max-attempts 5 --seed-start 0 --t9-push "$G_PUSH" --output "$TD/oracle" 2>&1 | tee "$TD/collect.log"
        saved "$TD/oracle_raw" 5 && echo "PASS g try (push $G_PUSH m)" ;;
    collect)
        mkdir -p "$EXP_DATA/G/T9"
        scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_collect_G_T9.csv" -- \
            ./vla_lab/collect_oracle.sh --task T9 --num-demos 50 --seed-start 0 --t9-push "$G_PUSH" --output "$EXP_DATA/G/T9/oracle" 2>&1 | tee -a "$EXP_DATA/G/T9/collect.log"
        saved "$EXP_DATA/G/T9/oracle_raw" 50 ;;
    build)
        ./export_dataset.sh --output "$EXP_DATA/G/T9/oracle" --format rby1 --validate 2>&1 | tee -a "$EXP_DATA/G/T9/export.log"
        INPUTS=()
        for T in $ALL_TASKS; do
            if [[ "$T" == "T9" ]]; then INPUTS+=("$EXP_DATA/G/T9/oracle"); else INPUTS+=("$BASE_DATA/$T/oracle"); fi
        done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$EXP_DATA/G/merged/RBY1-T1-T10-G" --repo-id local/RBY1-T1-T10-G
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$EXP_DATA/G/merged/RBY1-T1-T10-G" | tee "$EXP_DATA/G/merged/summary.txt"
        if [[ -f "$WIN" ]]; then   # four-image version, used only if both E and G go into the final model
            mkdir -p "$EXP_DATA/G4/T9"
            ./export_dataset.sh --output "$EXP_DATA/G4/T9/oracle" --raw-root "$EXP_DATA/G/T9/oracle_raw" \
                --log-dir "$EXP_DATA/G4/T9/export_logs" --format rby1 --fovea-windows "$WIN" --validate 2>&1 | tee -a "$EXP_DATA/G4/T9/export.log"
        fi ;;
    train)
        OUT="$RUNS/expG_t9push"
        [[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        export VLA_DATASET_ROOT="$EXP_DATA/G/merged/RBY1-T1-T10-G"
        [[ -f "$VLA_DATASET_ROOT/meta/info.json" ]] || { echo "$VLA_DATASET_ROOT 가 없습니다 (먼저 build)." >&2; exit 2; }
        scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_expG_t9push.csv" -- \
            ./vla_lab/train_smolvla.sh --output_dir "$OUT" --dataset.repo_id=local/RBY1-T1-T10-G 2>&1 | tee "$RUNS/train_expG_t9push.log" ;;
    *) echo "usage: g_exp.sh try|collect|build|train" >&2; exit 2 ;;
esac
