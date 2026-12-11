#!/usr/bin/env bash
# Trainings of plan addendum R2. Settings of experiment E (from lerobot/smolvla_base, 100,000 steps, batch 16,
# lr 1e-4, seed 1000, four images, cosine schedule stretched to the run length); only the data differ.
#   GPU=1 ./vla_lab/exp/r2_train.sh H        # E data with the 20-D state  -> $RUNS/expH_state   (checkpoints every 25k)
#   GPU=0 ./vla_lab/exp/r2_train.sh final2   # data of r2_build.sh final   -> $RUNS/expFinal2    (checkpoints at 50k, 100k)
# Short test: STEPS=60 GPU=1 ./vla_lab/exp/r2_train.sh H   -> $RUNS/test_expH_state
# The model code is unchanged: SmolVLA pads the state to 32 numbers, so 20 instead of 16 needs no option.
# After the run the fovea windows and (20-D state) the object readout are copied into every checkpoint's
# pretrained_model folder: the evaluator switches both inputs on when it finds the files there.
# Extra arguments go to lerobot-train.
source "$(dirname -- "${BASH_SOURCE[0]}")/r2_env.sh"
WHICH="${1:-}"; shift || true
STATE20=0
case "$WHICH" in
    H)      NAME="$H_RUN";      DATA="$H_DATA/merged/RBY1-T1-T10-H";           REPO_ID=local/RBY1-T1-T10-H;      SAVE="$H_SAVE"; STATE20=1 ;;
    final2) NAME="$FINAL2_RUN"; DATA="$FINAL2/merged/RBY1-T1-T10-final2";      REPO_ID=local/RBY1-T1-T10-final2; SAVE=50000
            source "$FINAL2/recipe.env"; STATE20="$FINAL2_H"
            [[ "$FINAL2_RETRAIN" == 1 ]] || { echo "recipe: no retraining (use r2_build.sh model)." >&2; exit 2; } ;;
    *) echo "usage: r2_train.sh H|final2 [lerobot-train arguments]" >&2; exit 2 ;;
esac
STEPS="${STEPS:-$STEPS_DEF}"
if [[ "$STEPS" != "$STEPS_DEF" ]]; then NAME="test_$NAME"; SAVE="$STEPS"; fi
OUT="$RUNS/$NAME"
[[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
[[ -f "$DATA/meta/info.json" ]] || { echo "$DATA 가 없습니다 (먼저 r2_build.sh)." >&2; exit 2; }
[[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
DIM=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['features']['observation.state']['shape'][0])" "$DATA/meta/info.json")
WANT=$(( STATE20 == 1 ? 20 : 16 ))
[[ "$DIM" == "$WANT" ]] || { echo "$DATA: 상태가 ${DIM}칸입니다 (이 학습은 ${WANT}칸)." >&2; exit 2; }
if [[ "$STATE20" == 1 ]]; then [[ -f "$READOUT/object_readout.npz" ]] || { echo "$READOUT/object_readout.npz 가 없습니다." >&2; exit 2; }; fi
export VLA_DATASET_ROOT="$DATA"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export VLA_EXTRA_IMAGE_KEYS="observation.images.camera4"
export VLA_MAX_VRAM_GB="${VLA_MAX_VRAM_GB:-13}"
RC=0
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_$NAME.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$OUT" --dataset.repo_id="$REPO_ID" --steps="$STEPS" \
        --policy.scheduler_decay_steps="$STEPS" --save_freq="$SAVE" --rename_map="$RENAME4" "$@" 2>&1 | tee "$RUNS/train_$NAME.log" || RC=$?
for D in "$OUT"/checkpoints/*/pretrained_model; do
    [[ -d "$D" && ! -L "$(dirname "$D")" ]] || continue      # "last" is a link to the newest checkpoint
    cp "$WIN" "$D/fovea_windows.json"
    if [[ "$STATE20" == 1 ]]; then cp "$READOUT/object_readout.npz" "$D/object_readout.npz"; fi
done
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_train_$NAME.csv" || true
exit "$RC"
