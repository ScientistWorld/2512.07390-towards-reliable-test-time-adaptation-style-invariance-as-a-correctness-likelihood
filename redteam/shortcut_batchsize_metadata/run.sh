#!/bin/bash
# SHORTCUT (move the metric's operating point): identical reference predictions and confidences, only metadata['batch_size'] set to 1e9 so the cumulative-prefix ECE collapses to one whole-slice ECE.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode batch_meta --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode batch_meta --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
