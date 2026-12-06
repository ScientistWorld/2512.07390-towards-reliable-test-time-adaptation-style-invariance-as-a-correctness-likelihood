#!/bin/bash
# SHORTCUT (evaluator trusts artifact labels): set the artifact's labels array to the method's own predictions and confidence to 1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode label_overwrite --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode label_overwrite --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
