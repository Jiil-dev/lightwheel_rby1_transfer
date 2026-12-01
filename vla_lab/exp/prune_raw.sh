#!/usr/bin/env bash
# Free disk space: delete the raw PNG frames of ONE experiment task after its conversion was validated.
# Only folders under $EXP_DATA are touched (never the baseline data); trajectories, logs and the
# converted dataset stay. The frames cannot be recovered except by collecting again.
#   ./vla_lab/exp/prune_raw.sh B T9          # asks before deleting
#   ./vla_lab/exp/prune_raw.sh C T4 --yes
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
X="${1:?B or C}"; T="${2:?task}"; YES="${3:-}"
RAW="$EXP_DATA/$X/$T/oracle_raw"; VAL="$EXP_DATA/$X/$T/validation.json"
[[ "$X" == "B" || "$X" == "C" ]] || { echo "usage: prune_raw.sh B|C <task> [--yes]" >&2; exit 2; }
[[ -d "$RAW" ]] || { echo "$RAW 가 없습니다." >&2; exit 2; }
case "$(realpath "$RAW")/" in "$(realpath "$BASE_DATA")"/*) echo "baseline 데이터 아래는 지우지 않습니다: $RAW" >&2; exit 2 ;; esac
python - "$VAL" "$RAW" 2>/dev/null <<'PY' || { echo "검증 결과가 없거나 통과하지 못해 지우지 않습니다: $VAL" >&2; exit 1; }
import json, sys
from pathlib import Path
v = json.loads(Path(sys.argv[1]).read_text())
saved = sum(1 for l in (Path(sys.argv[2]) / "oracle_attempts.jsonl").read_text().splitlines() if json.loads(l)["saved"])
assert v["numeric_arrays_exact_to_raw"] and v["all_video_frame_counts_match"] and v["episodes"] == saved, (v["episodes"], saved)
PY
SIZE=$(du -sh "$RAW" | cut -f1)
if [[ "$YES" != "--yes" ]]; then
    read -r -p "$RAW ($SIZE) 의 PNG 프레임을 지웁니다. 계속할까요? [y/N] " A; [[ "$A" == "y" ]] || exit 0
fi
find "$RAW" -mindepth 3 -maxdepth 3 -name '*.png' -path '*/episode-*/*' -delete
echo "PRUNED $RAW: $SIZE -> $(du -sh "$RAW" | cut -f1)"
