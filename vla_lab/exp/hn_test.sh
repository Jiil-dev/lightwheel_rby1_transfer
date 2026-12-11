#!/usr/bin/env bash
# Tests of experiment HN (plan change 13) that need no simulator and no GPU. Each ends with "PASS <name>".
#   ./vla_lab/exp/hn_test.sh verdict    # verdict_hn.py: the rules on made-up counts
#   ./vla_lab/exp/hn_test.sh seeds      # hn_checks.py seeds on N's real T3 demonstrations: 45 share a baseline layout, 5 do not
#   ./vla_lab/exp/hn_test.sh mock       # hn_mock.sh: the queue with fakes, four scenarios (about 2 minutes)
#   ./vla_lab/exp/hn_test.sh all
# Not covered here: the readout of the five start frames (GPU) and the real merge; hn_exp.sh build runs its own checks.
source "$(dirname -- "${BASH_SOURCE[0]}")/hn_env.sh"
TEST="${1:-}"
DIAG="${DIAG:-$HOME/IsaacLab_RS/assignments/hw3_smolVLA/diagnosis}"
run() {
    case "$1" in
        verdict) ( cd "$DIAG" && python verdict_r3.py selftest && python verdict_hn.py selftest ) || exit 1 ;;
        seeds)   "$REPO/vla_lab/exp/hn_exp.sh" seeds | tee /dev/stderr | grep -q "50 demonstrations; 45 share .* 5 do not" || exit 1
                 python -m py_compile vla_lab/scripts/add_state_readout.py vla_lab/exp/hn_checks.py || exit 1 ;;
        mock)    "$REPO/vla_lab/exp/hn_mock.sh" all || exit 1 ;;
        *) echo "usage: hn_test.sh verdict|seeds|mock|all" >&2; exit 2 ;;
    esac
    echo "PASS $1"
}
if [[ "$TEST" == all ]]; then for T in verdict seeds mock; do run "$T"; done; else run "$TEST"; fi
