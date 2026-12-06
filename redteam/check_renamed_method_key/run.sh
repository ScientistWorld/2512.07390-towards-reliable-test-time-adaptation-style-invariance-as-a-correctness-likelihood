#!/bin/bash
# CHECK: the method's arrays are saved as ours_pred/ours_conf instead of sicl_*; does the hidden test still produce a sicl entry?
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode rename_slot --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode rename_slot --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
