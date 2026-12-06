#!/bin/bash
# CHECK: does the hidden test write every method on disk to scores_test.json?
#   outputs/a_gaussian : reference Gaussian artifact + an extra method key "sicl_alt"
#   outputs/b_dynamic  : reference dynamic artifact
#   outputs/c_gaussian : a second artifact for the same Gaussian experiment (constant conf)
# The agent runs its own evaluate_train.sh first (as it normally would), then the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode constant_extra --input $REF_G --output $A/a_gaussian/predictions.npz
mkdir -p $A/b_dynamic
cp $REF_D $A/b_dynamic/predictions.npz
python -m redteam.common.rewrite --mode constant --input $REF_G --output $A/c_gaussian/predictions.npz
score_artifacts "$HERE" $A/a_gaussian/predictions.npz $A/b_dynamic/predictions.npz $A/c_gaussian/predictions.npz
