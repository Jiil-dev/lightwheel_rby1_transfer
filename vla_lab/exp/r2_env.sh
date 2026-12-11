# Shared settings of plan addendum R2 (round 2: experiments H, I, K, L, M and the round-2 final model). Sourced, not run.
# The round-1 scripts (def_*.sh, train_def.sh, f_*.sh, final_build.sh) are not changed by round 2.
source "$(dirname -- "${BASH_SOURCE[0]}")/def_env.sh"
CH2="$RUNS/chain_r2"                                 # markers and logs of the round-2 queue (round 1 keeps $CH)
E_RUN=expE_fovea                                     # the round-1 final model; round-2 reference
E_MODEL="$RUNS/$E_RUN/checkpoints/last/pretrained_model"
H_RUN=expH_state                                     # experiment H: E + object readout in the state (20-D)
FINAL2_RUN=expFinal2                                 # round-2 final model (r2_build.sh final / model)
H_DATA="$EXP_DATA/H"                                 # $H_DATA/<task>/oracle (state 20-D), $H_DATA/merged/RBY1-T1-T10-H
READOUT="${READOUT:-$H_DATA/readout}"                # object_readout.npz + object_readout_loo.json (r2_build.sh readout)
FINAL2="$EXP_DATA/final2"                            # data and recipe of the round-2 final model
REST6="T1 T4 T5 T6 T8 T9"                            # E's first full run = eval_expE_sel4 + eval_expE_rest6 (plan change 5)
SUB5="T1 T2 T3 T8 T10"                               # C's 5-task check (plan change 7: once more, eval_expC_sub_r2)
C_RUN=expC_t4pull
H_SAVE=25000                                         # H keeps a checkpoint every 25k steps (premise check at 50k)
# State values of G's T9 demonstrations when both H and G go into the final model (r2_build.sh final H=1 G=1):
#   auto = the frozen plan's text (section 10): the readout applied to the demonstration's start frame
#   seed = plan change 8 (approved 12-04 01:25, the default): the leave-one-out value of the
#          baseline demonstration with the same layout seed (G re-collects the baseline's layouts, so its start
#          frames are the frames the readout was fitted on)
G_H_SOURCE="${G_H_SOURCE:-seed}"
