#!/usr/bin/env bash
# Experiment HN (plan change 13): the training data of N with the 20-D state of H.
#   ./vla_lab/exp/hn_exp.sh seeds            # no GPU: which of N's T3 demonstrations share a layout seed with a saved baseline
#                                            #         demonstration (their state values are that demonstration's leave-one-out
#                                            #         values) and which do not (the readout is applied to their start frame)
#   GPU=1 ./vla_lab/exp/hn_exp.sh build      # GPU, about 2 GB for a minute, then the merge (about 10 min):
#                                            #   T3 = N's demonstrations + state values (seed, else start frame)
#                                            #   T4 = C's demonstrations + zeros (only if N's recipe holds R3_C=1)
#                                            #   the other tasks = H's task sets (built for experiment H, leave-one-out values)
#                                            #   -> $EXP_DATA/HN/merged/RBY1-T1-T10-HN, inputs.txt, recipe.env
#   ./vla_lab/exp/hn_exp.sh check            # the merged set against N's and H's merged sets
# Training: hn_train.sh. The inputs are only read: N's raw frames (start frames of five demonstrations) must still exist.
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
chk() { PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" python vla_lab/exp/hn_checks.py "$@"; }
h_copy() {   # h_copy <input dataset> <output dataset> [add_state_readout.py arguments]
    local in="$1" out="$2"; shift 2
    PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" ./run_python.sh vla_lab/scripts/add_state_readout.py \
        --input "$in" --output "$out" --readout "$READOUT" "$@"
}
case "${1:-}" in
    seeds)
        chk seeds "$N4" "$BASE_DATA" "$READOUT" ;;
    build)
        [[ -f "$N_DATA/recipe.env" ]] || { echo "$N_DATA/recipe.env 가 없습니다 (N의 데이터가 먼저)." >&2; exit 2; }
        source "$N_DATA/recipe.env"
        [[ "$R3_N" == 1 ]] || { echo "N's recipe holds R3_N=$R3_N: HN needs N's T3 demonstrations." >&2; exit 2; }
        [[ ! -e "$HN_DATA/recipe.env" && ! -e "$HN_DATA/merged" && ! -e "$HN_DATA/h" ]] || { echo "$HN_DATA 에 recipe.env, merged 또는 h 가 이미 있습니다. 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        [[ -f "$READOUT/object_readout.npz" && -f "$E_MODEL/model.safetensors" ]] || { echo "$READOUT/object_readout.npz 또는 $E_MODEL 이 없습니다." >&2; exit 2; }
        mkdir -p "$HN_DATA/h"
        chk seeds "$N4" "$BASE_DATA" "$READOUT" | tee "$HN_DATA/seeds.log" || exit 1
        h_copy "$N4" "$HN_DATA/h/T3" --source seedpng --data-root "$BASE_DATA" --policy "$E_MODEL" 2>&1 | tee -a "$HN_DATA/h.log" || exit 1
        chk t3 "$HN_DATA/h/T3" "$N4" "$BASE_DATA" "$READOUT" | tee -a "$HN_DATA/h.log" || exit 1
        if [[ "$R3_C" == 1 ]]; then
            h_copy "$EXP_DATA/C4/T4/oracle" "$HN_DATA/h/T4" --source auto --policy "$E_MODEL" 2>&1 | tee -a "$HN_DATA/h.log" || exit 1
        fi
        INPUTS=()
        for T in $ALL_TASKS; do
            if [[ "$T" == T3 ]]; then INPUTS+=("$HN_DATA/h/T3")
            elif [[ "$T" == T4 && "$R3_C" == 1 ]]; then INPUTS+=("$HN_DATA/h/T4")
            else INPUTS+=("$H_DATA/$T/oracle"); fi
        done
        for D in "${INPUTS[@]}"; do [[ -f "$D/meta/info.json" ]] || { echo "$D 가 없습니다." >&2; exit 2; }; done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$HN_DATA/merged/RBY1-T1-T10-HN" --repo-id local/RBY1-T1-T10-HN || exit 1
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$HN_DATA/merged/RBY1-T1-T10-HN" | tee "$HN_DATA/merged/summary.txt"
        printf '%s\n' "${INPUTS[@]}" > "$HN_DATA/inputs.txt"
        printf 'HN_N=1\nHN_C=%s\nHN_CLOSE=%s\n' "$R3_C" "$R3_CLOSE" > "$HN_DATA/recipe.env"
        echo "HN DATA built: N=1 C=$R3_C, state 20-D -> $HN_DATA/merged/RBY1-T1-T10-HN" ;;
    check)
        source "$HN_DATA/recipe.env"
        chk merged "$HN_DATA/merged/RBY1-T1-T10-HN" "$N_DATA/merged/RBY1-T1-T10-N" "$H_DATA/merged/RBY1-T1-T10-H" "$HN_DATA/inputs.txt" "$HN_C" ;;
    *) echo "usage: hn_exp.sh seeds | build | check" >&2; exit 2 ;;
esac
