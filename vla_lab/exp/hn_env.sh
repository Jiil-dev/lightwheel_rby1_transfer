# Shared settings of experiment HN (plan change 13): H's state input (object position, 20-D state) on N's training
# data (E's demonstrations with T3 from N and, if C went in, T4 from C). Sourced, not run. Nothing of rounds 2 and 3 changes.
source "$(dirname -- "${BASH_SOURCE[0]}")/r3_env.sh"
HN_RUN=expHN_state                                   # the trained model
HN_DATA="$EXP_DATA/HN"                               # $HN_DATA/h/T3, h/T4 (the changed tasks, 20-D), merged/RBY1-T1-T10-HN, inputs.txt, recipe.env
HN_SAVE=25000                                        # checkpoints every 25k steps
