# Shared settings of the team-07 experiments (sourced by the scripts in this folder).
#   baseline data and run : $BASE_DATA/T*/oracle, $RUNS/smolvla_t1_t10        (never written here)
#   experiment data       : $EXP_DATA/<B|C>/...                               (new folders only)
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_DATA="${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab"
EXP_DATA="${EXP_DATA:-$HOME/datasets/vla_lab_exp}"
RUNS="${VLA_RUNS:-$HOME/vla_lab_runs}"
ALL_TASKS="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
B_TASKS="T1 T2 T3 T7 T8 T9 T10"     # tasks with an object grasp (T4-T6 keep the baseline demonstrations)
B_OFFSET=0.05                       # max sideways offset of the executed hand (m)
C_PULL=0.19                         # T4: metres the hand pulls the drawer handle back (baseline 0.14)
if [[ "${CONDA_DEFAULT_ENV:-}" != "vla-lab" ]]; then
    echo "conda activate vla-lab 를 먼저 실행하십시오." >&2; exit 2
fi
if command -v powerprofilesctl >/dev/null && [[ "$(powerprofilesctl get)" != "performance" ]]; then
    echo "주의: 전원 프로필이 performance가 아닙니다 ($(powerprofilesctl get)). 시뮬레이터가 2배 이상 느려집니다." >&2
fi
cd "$REPO"
# Run a long job in its own systemd scope (an out-of-memory kill then stops this job only) where a user
# systemd session is available; otherwise run it directly.
if command -v systemd-run >/dev/null && systemd-run --user --scope --quiet -- true 2>/dev/null; then
    scoped() { systemd-run --user --scope --quiet -- "$@"; }
else
    scoped() { "$@"; }
fi
