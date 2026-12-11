#!/usr/bin/env bash
# Plan addendum R2: readout, data of experiment H, data and model folder of the round-2 final model.
#   GPU=0 ./vla_lab/exp/r2_build.sh readout          # fit the object readout on the baseline demonstrations (GPU, 1-2 min, ~2 GB)
#                                                    #   -> $READOUT/object_readout.npz, object_readout_loo.json; prints PREMISE 1 and the dtype check
#   ./vla_lab/exp/r2_build.sh hdata                  # E's ten task datasets with the 20-D state -> $H_DATA/<task>/oracle, merged -> $H_DATA/merged
#   ./vla_lab/exp/r2_build.sh c4                     # four-image conversion of C's T4 demonstrations (needed for C=1)
#   GPU=0 ./vla_lab/exp/r2_build.sh final H=1 I=0 L=0 M=0 G=0 C=0
#       the round-2 final model from the verdicts (plan R2 section 10); each argument is 1 (goes in) or 0:
#         H  object readout in the state (20-D)          I  zero start noise (eval_options.json in the model folder)
#         L  + the 150 ordinary demonstrations of the control (T2 T3 T10)      M  + the 150 takeover demonstrations (not with L)
#         G  T9 demonstrations of experiment G             C  T4 demonstrations of experiment C
#       Writes $FINAL2/recipe.env. When data change (L, M, G or C) it also builds $FINAL2/merged/RBY1-T1-T10-final2 and
#       FINAL2_RETRAIN=1 (then: r2_train.sh final2). Otherwise no training: the E or H model is the base.
#       With H=1 the changed or added demonstrations get their state values from the same readout (GPU needed).
#   ./vla_lab/exp/r2_build.sh model                  # after `final` (and after r2_train.sh final2 when retraining): complete
#                                                    #   $RUNS/expFinal2/checkpoints/last/pretrained_model (copies the base model when
#                                                    #   nothing is retrained; adds fovea windows, readout and eval_options.json as the recipe says)
# Baseline data and the E, H runs are only read.
source "$(dirname -- "${BASH_SOURCE[0]}")/r2_env.sh"
MODE="${1:-}"; shift || true
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
h_copy() {   # h_copy <input dataset> <output dataset> [add_state_readout.py arguments]: the same dataset with the 20-D state
    local in="$1" out="$2"; shift 2
    [[ -f "$in/meta/info.json" ]] || { echo "$in 가 없습니다 (먼저 변환)." >&2; return 2; }
    PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" ./run_python.sh vla_lab/scripts/add_state_readout.py \
        --input "$in" --output "$out" --readout "$READOUT" "$@"
}
case "$MODE" in
    readout)
        [[ -f "$E_MODEL/model.safetensors" && -f "$E_MODEL/fovea_windows.json" ]] || { echo "$E_MODEL 에 E 모델이 없습니다." >&2; exit 2; }
        [[ ! -e "$READOUT/object_readout.npz" ]] || { echo "$READOUT 에 이미 있습니다. 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        mkdir -p "$READOUT"
        PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" ./run_python.sh vla_lab/scripts/object_readout.py fit \
            --policy "$E_MODEL" --windows "$E_MODEL/fovea_windows.json" --data-root "$BASE_DATA" --out "$READOUT" --dtype-check "$@" \
            2>&1 | tee "$READOUT/fit.log" ;;
    hdata)
        [[ -f "$READOUT/object_readout.npz" ]] || { echo "$READOUT/object_readout.npz 가 없습니다 (먼저 readout)." >&2; exit 2; }
        [[ ! -e "$H_DATA/merged" ]] || { echo "$H_DATA/merged 이 이미 있습니다. 옮기거나 지운 뒤 다시 실행하십시오." >&2; exit 2; }
        mkdir -p "$H_DATA"
        INPUTS=()
        for T in $ALL_TASKS; do
            [[ -d "$H_DATA/$T/oracle" ]] || h_copy "$EXP_DATA/E/$T/oracle" "$H_DATA/$T/oracle" --source loo 2>&1 | tee -a "$H_DATA/hdata.log"
            INPUTS+=("$H_DATA/$T/oracle")
        done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$H_DATA/merged/RBY1-T1-T10-H" --repo-id local/RBY1-T1-T10-H
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$H_DATA/merged/RBY1-T1-T10-H" | tee "$H_DATA/merged/summary.txt" ;;
    c4)
        [[ -f "$EXP_DATA/C4/T4/oracle/meta/info.json" ]] || "$REPO/vla_lab/exp/e_build.sh" export_c ;;
    final)
        H=""; I=""; L=""; M=""; G=""; C=""
        USAGE="usage: r2_build.sh final H=0|1 I=0|1 L=0|1 M=0|1 G=0|1 C=0|1"
        for KV in "$@"; do
            case "$KV" in H=[01]) H="${KV#H=}" ;; I=[01]) I="${KV#I=}" ;; L=[01]) L="${KV#L=}" ;; M=[01]) M="${KV#M=}" ;;
                G=[01]) G="${KV#G=}" ;; C=[01]) C="${KV#C=}" ;; *) echo "$USAGE" >&2; exit 2 ;; esac
        done
        [[ -n "$H" && -n "$I" && -n "$L" && -n "$M" && -n "$G" && -n "$C" ]] || { echo "$USAGE" >&2; exit 2; }
        [[ "$L$M" != "11" ]] || { echo "L=1 과 M=1 을 같이 줄 수 없습니다 (과업당 시범 100개 한도, 계획서 R2 10장)." >&2; exit 2; }
        [[ ! -e "$FINAL2/recipe.env" ]] || { echo "$FINAL2/recipe.env 가 이미 있습니다. $FINAL2 를 옮긴 뒤 다시 실행하십시오." >&2; exit 2; }
        mkdir -p "$FINAL2"
        BASE="$E_RUN"; [[ "$H" == 1 ]] && BASE="$H_RUN"
        RETRAIN=0; [[ "$L$M$G$C" == "0000" ]] || RETRAIN=1
        if [[ "$RETRAIN" == 1 ]]; then
            [[ ! -e "$FINAL2/merged" ]] || { echo "$FINAL2/merged 이 이미 있습니다." >&2; exit 2; }
            SRC=()                                   # four-image datasets, 16-D state
            for T in $ALL_TASKS; do
                if [[ "$T" == T4 && "$C" == 1 ]]; then SRC+=("$EXP_DATA/C4/T4/oracle")
                elif [[ "$T" == T9 && "$G" == 1 ]]; then SRC+=("$EXP_DATA/G4/T9/oracle")
                else SRC+=("$EXP_DATA/E/$T/oracle"); fi
            done
            if [[ "$L" == 1 ]]; then for T in $F_TASKS; do SRC+=("$EXP_DATA/Fc4/$T/extra"); done; fi
            if [[ "$M" == 1 ]]; then for T in $F_TASKS; do SRC+=("$EXP_DATA/F4/$T/takeover"); done; fi
            for D in "${SRC[@]}"; do [[ -f "$D/meta/info.json" ]] || { echo "$D 가 없습니다 (먼저 변환)." >&2; exit 2; }; done
            INPUTS=()
            if [[ "$H" == 1 ]]; then
                [[ -f "$READOUT/object_readout.npz" ]] || { echo "$READOUT/object_readout.npz 가 없습니다." >&2; exit 2; }
                for D in "${SRC[@]}"; do
                    case "$D" in
                        "$EXP_DATA/E/"*)  T="$(basename "$(dirname "$D")")"; O="$H_DATA/$T/oracle"      # built by hdata (leave-one-out values)
                                          [[ -f "$O/meta/info.json" ]] || { echo "$O 가 없습니다 (먼저 hdata)." >&2; exit 2; } ;;
                        "$EXP_DATA/F4/"*) O="$FINAL2/h/F4_$(basename "$(dirname "$D")")"                # takeover: no start frame -> recorded layout + noise
                                          h_copy "$D" "$O" --source layout 2>&1 | tee -a "$FINAL2/h.log" ;;
                        "$EXP_DATA/G4/"*) O="$FINAL2/h/G4_T9"                                           # same layouts as the baseline: see G_H_SOURCE (r2_env.sh)
                                          h_copy "$D" "$O" --source "$G_H_SOURCE" --policy "$E_MODEL" --data-root "$BASE_DATA" 2>&1 | tee -a "$FINAL2/h.log" ;;
                        *)                O="$FINAL2/h/$(basename "$(dirname "$(dirname "$D")")")_$(basename "$(dirname "$D")")"
                                          h_copy "$D" "$O" --source auto --policy "$E_MODEL" 2>&1 | tee -a "$FINAL2/h.log" ;;
                    esac
                    INPUTS+=("$O")
                done
            else
                INPUTS=("${SRC[@]}")
            fi
            ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
                --output "$FINAL2/merged/RBY1-T1-T10-final2" --repo-id local/RBY1-T1-T10-final2
            ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$FINAL2/merged/RBY1-T1-T10-final2" | tee "$FINAL2/merged/summary.txt"
            printf '%s\n' "${INPUTS[@]}" > "$FINAL2/inputs.txt"
        fi
        printf 'FINAL2_H=%s\nFINAL2_I=%s\nFINAL2_L=%s\nFINAL2_M=%s\nFINAL2_G=%s\nFINAL2_C=%s\nFINAL2_RETRAIN=%s\nFINAL2_BASE=%s\n' \
            "$H" "$I" "$L" "$M" "$G" "$C" "$RETRAIN" "$BASE" > "$FINAL2/recipe.env"
        if [[ "$H$I$RETRAIN" == "000" ]]; then echo "FINAL2 = none: nothing was supported, $E_RUN stays the final model (no r2_build.sh model, no adoption run)."
        elif [[ "$RETRAIN" == 1 ]]; then echo "FINAL2 data built: H=$H I=$I L=$L M=$M G=$G C=$C -> train with ./vla_lab/exp/r2_train.sh final2, then r2_build.sh model"
        else echo "FINAL2 = $BASE$([[ "$I" == 1 ]] && echo ' + zero start noise') (no retraining) -> r2_build.sh model"; fi ;;
    model)
        source "$FINAL2/recipe.env"
        [[ "$FINAL2_H$FINAL2_I$FINAL2_RETRAIN" != "000" ]] || { echo "recipe: nothing supported; the final model is $E_RUN." >&2; exit 2; }
        DST="$RUNS/$FINAL2_RUN/checkpoints/last/pretrained_model"
        if [[ "$FINAL2_RETRAIN" == 0 ]]; then
            SRCM="$RUNS/$FINAL2_BASE/checkpoints/last/pretrained_model"
            [[ -f "$SRCM/model.safetensors" ]] || { echo "$SRCM 에 모델이 없습니다." >&2; exit 2; }
            [[ ! -e "$RUNS/$FINAL2_RUN" ]] || { echo "$RUNS/$FINAL2_RUN 이 이미 있습니다." >&2; exit 2; }
            mkdir -p "$(dirname "$DST")"
            cp -rL "$SRCM" "$DST"
        fi
        [[ -f "$DST/model.safetensors" ]] || { echo "$DST 에 모델이 없습니다 (먼저 r2_train.sh final2)." >&2; exit 2; }
        [[ -f "$DST/fovea_windows.json" ]] || cp "$WIN" "$DST/fovea_windows.json"
        if [[ "$FINAL2_H" == 1 ]]; then [[ -f "$DST/object_readout.npz" ]] || cp "$READOUT/object_readout.npz" "$DST/object_readout.npz"
        else [[ ! -e "$DST/object_readout.npz" ]] || { echo "$DST 에 읽기 파일이 있는데 recipe는 H=0 입니다." >&2; exit 2; }; fi
        if [[ "$FINAL2_I" == 1 ]]; then printf '{"noise": "zero"}\n' > "$DST/eval_options.json"; else rm -f "${DST:?}/eval_options.json"; fi
        echo "FINAL2 MODEL $DST: $(ls "$DST" | tr '\n' ' ')" ;;
    *) echo "usage: r2_build.sh readout | hdata | c4 | final H= I= L= M= G= C= | model" >&2; exit 2 ;;
esac
