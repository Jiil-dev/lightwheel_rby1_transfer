#!/usr/bin/env bash
# Final model data, from the verdicts (plan addendum DEF revision 1, section 9). Each argument is 1 (goes in) or 0:
#   ./vla_lab/exp/final_build.sh E=1 F=1 C=1 [X=0] [G=0]
#     E=1 : every input with the fovea stream (training then uses four images)
#     F=1 : + the 200 takeover demonstrations of T2 T3 T7 T10
#     X=1 : + the 200 ordinary demonstrations of the control (only when F=0: with F those tasks are at 100 already)
#     C=1 : the T4 demonstrations of experiment C (longer pull) instead of the baseline T4
#     G=1 : the T9 demonstrations of the spare experiment G (deeper push) instead of the baseline T9
# X and G default to 0. Writes $EXP_DATA/final/merged/RBY1-T1-T10-final and $EXP_DATA/final/recipe.env
# (read by train_def.sh final). When no retraining is needed the script names the existing model and builds nothing:
#   only E -> expE_fovea ;  only X -> expFc_extra ;  nothing -> expA_steps100k.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
USAGE="usage: final_build.sh E=0|1 F=0|1 C=0|1 [X=0|1] [G=0|1]"
E=""; F=""; C=""; X=0; G=0
for KV in "$@"; do
    case "$KV" in E=[01]) E="${KV#E=}" ;; F=[01]) F="${KV#F=}" ;; C=[01]) C="${KV#C=}" ;; X=[01]) X="${KV#X=}" ;; G=[01]) G="${KV#G=}" ;;
        *) echo "$USAGE" >&2; exit 2 ;; esac
done
[[ -n "$E" && -n "$F" && -n "$C" ]] || { echo "$USAGE" >&2; exit 2; }
[[ "$F$X" != "11" ]] || { echo "F=1 과 X=1 을 같이 줄 수 없습니다 (넘겨받기 시범이 들어가면 일반 시범은 넣지 않습니다, 계획서 9장)." >&2; exit 2; }
case "$E$F$C$X$G" in
    00000) echo "FINAL MODEL = $A_RUN (no retraining; plan section 9)"; exit 0 ;;
    10000) echo "FINAL MODEL = expE_fovea (no retraining; plan section 9)"; exit 0 ;;
    00010) echo "FINAL MODEL = expFc_extra (no retraining; plan section 9)"; exit 0 ;;
esac
OUT="$EXP_DATA/final"
[[ ! -e "$OUT/merged" ]] || { echo "$OUT/merged 이 이미 있습니다. 옮기거나 지운 뒤 다시 실행하십시오." >&2; exit 2; }
S=""; [[ "$E" == 1 ]] && S=4      # folders of the four-image conversions end in 4 (C4, G4, F4, Fc4)
INPUTS=()
for T in $ALL_TASKS; do
    if [[ "$T" == T4 && "$C" == 1 ]]; then INPUTS+=("$EXP_DATA/C$S/T4/oracle")
    elif [[ "$T" == T9 && "$G" == 1 ]]; then INPUTS+=("$EXP_DATA/G$S/T9/oracle")
    elif [[ "$E" == 1 ]]; then INPUTS+=("$EXP_DATA/E/$T/oracle"); else INPUTS+=("$BASE_DATA/$T/oracle"); fi
done
if [[ "$F" == 1 ]]; then for T in $DEF_TASKS; do INPUTS+=("$EXP_DATA/F$S/$T/takeover"); done; fi
if [[ "$X" == 1 ]]; then for T in $DEF_TASKS; do INPUTS+=("$EXP_DATA/Fc$S/$T/extra"); done; fi
for D in "${INPUTS[@]}"; do [[ -f "$D/meta/info.json" ]] || { echo "$D 가 없습니다 (먼저 변환)." >&2; exit 2; }; done
mkdir -p "$OUT"
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
    --output "$OUT/merged/RBY1-T1-T10-final" --repo-id local/RBY1-T1-T10-final
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$OUT/merged/RBY1-T1-T10-final" | tee "$OUT/merged/summary.txt"
printf 'FINAL_E=%s\nFINAL_F=%s\nFINAL_C=%s\nFINAL_X=%s\nFINAL_G=%s\n' "$E" "$F" "$C" "$X" "$G" > "$OUT/recipe.env"
printf '%s\n' "${INPUTS[@]}" > "$OUT/inputs.txt"
echo "FINAL DATA built: E=$E F=$F C=$C X=$X G=$G -> train with ./vla_lab/exp/train_def.sh final"
