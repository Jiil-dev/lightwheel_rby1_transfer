#!/usr/bin/env bash
# Training of experiment HN (plan change 13): the settings of experiments E, H and N (from lerobot/smolvla_base,
# 100,000 steps, batch 16, lr 1e-4, seed 1000, four images, cosine schedule over the run length); the data are N's
# with the 20-D state of H.
#   GPU=1 ./vla_lab/exp/hn_train.sh          # data of hn_exp.sh build -> $RUNS/expHN_state   (checkpoints every 25k, about 13.5 h)
# Short test: STEPS=60 GPU=1 ./vla_lab/exp/hn_train.sh   -> $RUNS/test_expHN_state
# After the run the fovea windows and the object readout are copied into every checkpoint's pretrained_model folder
# (the evaluator switches the fourth image and the 20-D state on when it finds the files). Extra arguments go to lerobot-train.
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
NAME="$HN_RUN"; DATA="$HN_DATA/merged/RBY1-T1-T10-HN"; REPO_ID=local/RBY1-T1-T10-HN; SAVE="$HN_SAVE"
STEPS="${STEPS:-$STEPS_DEF}"
if [[ "$STEPS" != "$STEPS_DEF" ]]; then NAME="test_$NAME"; SAVE="$STEPS"; fi
OUT="$RUNS/$NAME"
[[ ! -e "$OUT" ]] || { echo "$OUT 이 이미 있습니다. 지우거나 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
[[ -f "$DATA/meta/info.json" ]] || { echo "$DATA 가 없습니다 (먼저 hn_exp.sh build)." >&2; exit 2; }
[[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
[[ -f "$READOUT/object_readout.npz" ]] || { echo "$READOUT/object_readout.npz 가 없습니다." >&2; exit 2; }
DIM=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['features']['observation.state']['shape'][0])" "$DATA/meta/info.json")
[[ "$DIM" == 20 ]] || { echo "$DATA: 상태가 ${DIM}칸입니다 (이 학습은 20칸)." >&2; exit 2; }
export VLA_DATASET_ROOT="$DATA"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export VLA_EXTRA_IMAGE_KEYS="observation.images.camera4"
export VLA_MAX_VRAM_GB="${VLA_MAX_VRAM_GB:-13}"
RC=0
scoped python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_$NAME.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$OUT" --dataset.repo_id="$REPO_ID" --steps="$STEPS" \
        --policy.scheduler_decay_steps="$STEPS" --save_freq="$SAVE" --rename_map="$RENAME4" "$@" 2>&1 | tee "$RUNS/train_$NAME.log" || RC=$?
for D in "$OUT"/checkpoints/*/pretrained_model; do
    [[ -d "$D" && ! -L "$(dirname "$D")" ]] || continue      # "last" is a link to the newest checkpoint
    cp "$WIN" "$D/fovea_windows.json"
    cp "$READOUT/object_readout.npz" "$D/object_readout.npz"
done
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_train_$NAME.csv" || true
[[ "$RC" != 0 || -f "$OUT/checkpoints/last/pretrained_model/model.safetensors" ]] || { echo "no model in $OUT/checkpoints/last" >&2; RC=1; }
[[ "$RC" != 0 || -f "$OUT/checkpoints/last/pretrained_model/object_readout.npz" ]] || { echo "no object readout in $OUT/checkpoints/last" >&2; RC=1; }
exit "$RC"
