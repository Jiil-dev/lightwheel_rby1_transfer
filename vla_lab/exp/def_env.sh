# Shared settings of plan addendum DEF (experiments D, E, F and the final model). Sourced, not run.
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
DEF_TASKS="T2 T3 T7 T10"            # selection tasks: the evaluations of D, E, F and the control run on these four
F_TASKS="T2 T3 T10"                 # tasks of the takeover and control collections (plan change 3, 12-03: T7 dropped,
                                    # the re-plan-10 A policy reaches its takeover states in 4 of 40 rollouts)
A_RUN=expA_steps100k                # the policy that drives the takeover rollouts (experiment A, last checkpoint)
F_SEED_START=1000                   # layout seeds of the new demonstrations (0-71 are used; evaluation seeds are 100000+)
F_QUOTA="approach=20,miss=20,held=10"
G_PUSH="${G_PUSH:-0.04}"            # spare experiment G: metres past the closed position of the last T9 drawer push (baseline 0.012)
WIN="${FOVEA_WINDOWS:-$REPO/vla_lab/exp/fovea_windows.json}"   # fovea windows of experiment E (fixed before E training)
CH="$RUNS/chain_def"                # markers and logs of the queue
STEPS_DEF=100000                    # every new training: 100k steps, batch 16, seed 1000 (plan section 4)
RENAME4='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3", "observation.images.fovea": "observation.images.camera4"}'
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# X = F (takeover) or Fc (count-matched control): folder name of its demonstrations and marker prefix
demo_name() { case "$1" in F) echo takeover ;; Fc) echo extra ;; *) echo "F or Fc" >&2; return 2 ;; esac; }
