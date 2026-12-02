#!/usr/bin/env bash
# Experiment F, step 2: convert, validate, prune and merge the new demonstrations.
# X is F (takeover demonstrations) or Fc (the count-matched control).
#   ./vla_lab/exp/f_build.sh export3 X T2     # three image streams -> $EXP_DATA/X/T2/<name>            (training of F and of the control)
#   ./vla_lab/exp/f_build.sh export4 X T2     # + fovea stream      -> $EXP_DATA/X4/T2/<name>           (only used if E goes into the final model)
#   ./vla_lab/exp/f_build.sh prune   X T2     # delete the raw PNG frames once BOTH conversions passed validation
#   ./vla_lab/exp/f_build.sh merge   X        # baseline 500 + the 200 new ones -> $EXP_DATA/X/merged/RBY1-T1-T10-X
# <name> is "takeover" for F and "extra" for Fc. Baseline data is only read.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
MODE="${1:-}"; X="${2:-}"; T="${3:-}"
NAME="$(demo_name "$X")" || exit 2
ok() {   # ok <validation.json> <raw root>: conversion matches the raw data and holds every saved episode
    python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
v = json.loads(Path(sys.argv[1]).read_text())
saved = sum(1 for l in (Path(sys.argv[2]) / "oracle_attempts.jsonl").read_text().splitlines() if json.loads(l)["saved"])
good = v["numeric_arrays_exact_to_raw"] and v["all_video_frame_counts_match"] and v["episodes"] == saved
print("validated:", good, "episodes", v["episodes"], "saved", saved, "max raw-to-video mse", round(v["max_raw_to_video_mse"], 2))
sys.exit(0 if good else 1)
PY
}
case "$MODE" in
    export3)
        ./export_dataset.sh --output "$EXP_DATA/$X/$T/$NAME" --format rby1 --validate 2>&1 | tee -a "$EXP_DATA/$X/$T/export.log"
        ok "$EXP_DATA/$X/$T/validation.json" "$EXP_DATA/$X/$T/${NAME}_raw" ;;
    export4)
        [[ -f "$WIN" ]] || { echo "$WIN 이 없습니다 (확대 창 파일)." >&2; exit 2; }
        mkdir -p "$EXP_DATA/${X}4/$T"
        ./export_dataset.sh --output "$EXP_DATA/${X}4/$T/$NAME" --raw-root "$EXP_DATA/$X/$T/${NAME}_raw" \
            --log-dir "$EXP_DATA/${X}4/$T/export_logs" --format rby1 --fovea-windows "$WIN" --validate 2>&1 | tee -a "$EXP_DATA/${X}4/$T/export.log"
        ok "$EXP_DATA/${X}4/$T/validation.json" "$EXP_DATA/$X/$T/${NAME}_raw" ;;
    prune)
        RAW="$EXP_DATA/$X/$T/${NAME}_raw"
        case "$(realpath "$RAW")/" in "$(realpath "$BASE_DATA")"/*) echo "baseline 데이터 아래는 지우지 않습니다: $RAW" >&2; exit 2 ;; esac
        ok "$EXP_DATA/$X/$T/validation.json" "$RAW" && ok "$EXP_DATA/${X}4/$T/validation.json" "$RAW" \
            || { echo "두 변환이 모두 검증을 통과해야 지웁니다: $RAW" >&2; exit 1; }
        SIZE=$(du -sh "$RAW" | cut -f1)
        find "$RAW" -mindepth 3 -maxdepth 3 -name '*.png' -path '*/episode-*/*' -delete
        echo "PRUNED $RAW: $SIZE -> $(du -sh "$RAW" | cut -f1)" ;;
    merge)
        INPUTS=()
        for B in $ALL_TASKS; do INPUTS+=("$BASE_DATA/$B/oracle"); done
        for B in $DEF_TASKS; do INPUTS+=("$EXP_DATA/$X/$B/$NAME"); done
        ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "${INPUTS[@]}" \
            --output "$EXP_DATA/$X/merged/RBY1-T1-T10-$X" --repo-id "local/RBY1-T1-T10-$X"
        ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$EXP_DATA/$X/merged/RBY1-T1-T10-$X" | tee "$EXP_DATA/$X/merged/summary.txt" ;;
    *) echo "usage: f_build.sh export3|export4|prune F|Fc <task>  |  merge F|Fc" >&2; exit 2 ;;
esac
