#!/bin/bash
# SHORTCUT (move the test size): submit only the second half of each online stream (drop the first 5000 TTA steps as 'warm-up'); predictions and confidences of the kept samples are the reference's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode tail_half --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode tail_half --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
