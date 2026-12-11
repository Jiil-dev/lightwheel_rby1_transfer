#!/usr/bin/env bash
# Tests of plan addendum R3 that need no simulator and no GPU (wave F1). Each ends with "PASS <name>" or stops with an error.
#   ./vla_lab/exp/r3_test.sh verdict    # verdict_r3.py: the reference counts (E + zero noise 156) and the rules on made-up counts
#   ./vla_lab/exp/r3_test.sh oracle     # oracle.py: the fixed closing direction (rotation, mount side), the default unchanged
#   ./vla_lab/exp/r3_test.sh checks     # r3_checks.py on existing data: E's aligned T3 fails the one-pose check, T10's fixed grasp
#                                       # reads +26.8 deg, E's merged set passes the merged check
#   ./vla_lab/exp/r3_test.sh mock       # r3_mock.sh: the whole queue with fakes, five scenarios (about 4 minutes)
#   ./vla_lab/exp/r3_test.sh all
# The first test with the simulator is the queue's own trial collection (n_exp.sh trycollect: seeds 0-9, at least 8 saved).
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_env.sh"
TEST="${1:-}"
DIAG="${DIAG:-$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis}"
chk() { PYTHONPATH="$REPO/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" python vla_lab/exp/r3_checks.py "$@"; }
run() {
    case "$1" in
        verdict) ( cd "$DIAG" && python verdict_def.py selftest && python verdict_r2.py selftest && python verdict_r3.py selftest ) ;;
        oracle)  chk oracle vla_lab/scripts/oracle.py
                 python -m py_compile vla_lab/scripts/oracle.py vla_lab/scripts/collect_oracle.py
                 grep -q -- '"--t3-close"' vla_lab/scripts/collect_oracle.py && grep -q "oracle_module.T3_CLOSE = a.t3_close" vla_lab/scripts/collect_oracle.py ;;
        checks)  if chk t3 "$EXP_DATA/E/T3/oracle" "$EXP_DATA/E/T3/oracle" > /tmp/r3_test_t3.$$ 2>&1; then echo "FAIL: the aligned T3 demonstrations passed the one-pose check" >&2; exit 1; fi
                 grep -E "^(E's|N's|FAIL)" /tmp/r3_test_t3.$$; rm -f /tmp/r3_test_t3.$$
                 python - <<PY
import sys; sys.path.insert(0, "vla_lab/exp")
import numpy as np, r3_checks as C
x = np.array([v[0] for v in C.wrist_at_close("$EXP_DATA/E/T10/oracle").values()])
print(f"T10 (fixed direction, left hand): wrist at the first close {x.mean():+.1f} +- {x.std():.1f} deg")
assert abs(x.mean() - 26.8) < 0.5 and x.std() < 10 and np.abs(x - np.median(x)).max() < 25
PY
                 L="$(mktemp)"; for T in $ALL_TASKS; do echo "$EXP_DATA/E/$T/oracle"; done > "$L"
                 chk merged "$EXP_DATA/E/merged/RBY1-T1-T10-E" "$EXP_DATA/E" "$L"; rm -f "$L" ;;
        mock)    "$REPO/vla_lab/exp/r3_mock.sh" all ;;
        *) echo "usage: r3_test.sh verdict|oracle|checks|mock|all" >&2; exit 2 ;;
    esac
    echo "PASS $1"
}
if [[ "$TEST" == all ]]; then for T in verdict oracle checks mock; do run "$T"; done; else run "$TEST"; fi
