# Shared settings of plan addendum R3 (experiment N: T3 demonstrations with a fixed closing direction, and the
# final stage: candidates compared with zero start noise). Sourced, not run. Round-2 files are not changed.
source "$(dirname -- "${BASH_SOURCE[0]}")/r2_env.sh"
N_RUN=expN_t3fix                                     # the trained candidate: E's data with T3 from N (and T4 from C if C passed)
N_DATA="$EXP_DATA/N"                                 # $N_DATA/close_<angle>/T3/oracle(_raw), $N_DATA/merged/RBY1-T1-T10-N, recipe.env
N4="$EXP_DATA/N4/T3/oracle"                          # four-image conversion of N's T3 demonstrations
N_CLOSE_FIRST=90; N_CLOSE_SECOND=-90                 # closing axis (deg, robot frame): +y first, then -y (plan R3 section 2.2)
N_TRY=10; N_TRY_PASS=8                               # trial: the first 10 seeds, at least 8 saved
N_SAVE=25000                                         # checkpoints every 25k steps
N_WRIST_SD=10; N_WRIST_DEV=25                        # data check: wrist joint at the close, sd and largest distance from the median (deg)
N_SEL_X="T2 T3"; N_SEL_Y="T7 T10"                    # selection tasks first, split over the two lanes ...
N_REST_X="T9 T6"; N_REST_Y="T1 T4 T5 T8"             # ... then the other six (about 3.6 h per lane)
CUT1="${CUT1:-2026-12-06 18:00}"                     # cut rule 1 (plan change 10): later verdicts of M, H, C do not count
CUT_C="${CUT_C:-2026-12-06 13:00}"                   # N's training does not wait for C's verdict beyond this time (plan R3 section 3)
