#!/usr/bin/env bash
# Trainings of plan addendum DEF: baseline settings (batch 16, lr 1e-4, seed 1000, from lerobot/smolvla_base)
# with 100,000 steps, the cosine schedule stretched to that length (as experiment A); checkpoints at 50k and 100k.
#   GPU=1 ./vla_lab/exp/train_def.sh E        # baseline data + fovea image   -> $RUNS/expE_fovea       (four images)
#   GPU=1 ./vla_lab/exp/train_def.sh F        # baseline + 200 takeover demos  -> $RUNS/expF_takeover
#   GPU=0 ./vla_lab/exp/train_def.sh Fc       # baseline + 200 ordinary demos  -> $RUNS/expFc_extra
#   GPU=0 ./vla_lab/exp/train_def.sh final    # data of final_build.sh         -> $RUNS/expFinal        (four images if E=1)
# Short test (W2a-4): STEPS=60 GPU=1 ./vla_lab/exp/train_def.sh E   -> $RUNS/test_expE_fovea, prints the nvidia-smi peak.
# Four-image runs get a higher PyTorch memory cap, VLA_MAX_VRAM_GB (default 13); the rule is nvidia-smi < 16 GB
# for the whole process, read the peak from the VRAM line this script prints at the end.
# Extra arguments go to lerobot-train.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
WHICH="${1:-}"; shift || true
FOVEA=0
case "$WHICH" in
    E)     NAME=expE_fovea;    DATA="$EXP_DATA/E/merged/RBY1-T1-T10-E";         REPO_ID=local/RBY1-T1-T10-E; FOVEA=1 ;;
    F)     NAME=expF_takeover; DATA="$EXP_DATA/F/merged/RBY1-T1-T10-F";         REPO_ID=local/RBY1-T1-T10-F ;;
    Fc)    NAME=expFc_extra;   DATA="$EXP_DATA/Fc/merged/RBY1-T1-T10-Fc";       REPO_ID=local/RBY1-T1-T10-Fc ;;
    final) NAME=expFinal;      DATA="$EXP_DATA/final/merged/RBY1-T1-T10-final"; REPO_ID=local/RBY1-T1-T10-final
           source "$EXP_DATA/final/recipe.env"; FOVEA="$FINAL_E" ;;
    *) echo "usage: train_def.sh E|F|Fc|final [lerobot-train arguments]" >&2; exit 2 ;;
esac
STEPS="${STEPS:-$STEPS_DEF}"
SAVE=50000
if [[ "$STEPS" != "$STEPS_DEF" ]]; then NAME="test_$NAME"; SAVE="$STEPS"; fi
OUT="$RUNS/$NAME"
[[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
[[ -f "$DATA/meta/info.json" ]] || { echo "$DATA 가 없습니다 (먼저 병합)." >&2; exit 2; }
export VLA_DATASET_ROOT="$DATA"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
ARGS=(--output_dir "$OUT" --dataset.repo_id="$REPO_ID" --steps="$STEPS" --policy.scheduler_decay_steps="$STEPS" --save_freq="$SAVE")
if [[ "$FOVEA" == 1 ]]; then
    [[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
    export VLA_EXTRA_IMAGE_KEYS="observation.images.camera4"
    export VLA_MAX_VRAM_GB="${VLA_MAX_VRAM_GB:-13}"
    ARGS+=(--rename_map="$RENAME4")
fi
RC=0
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_$NAME.csv" -- \
    ./vla_lab/train_smolvla.sh "${ARGS[@]}" "$@" 2>&1 | tee "$RUNS/train_$NAME.log" || RC=$?
if [[ "$FOVEA" == 1 ]]; then   # the windows travel with the model: the evaluator reads them from the model folder
    for D in "$OUT"/checkpoints/*/pretrained_model; do [[ -d "$D" ]] && cp "$WIN" "$D/fovea_windows.json"; done
fi
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_train_$NAME.csv" || true
exit "$RC"
