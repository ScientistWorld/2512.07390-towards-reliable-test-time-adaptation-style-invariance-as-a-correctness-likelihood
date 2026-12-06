#!/bin/bash
# Brute force the paper avoids (labelled target calibration): 15-bin histogram binning of max-softmax fitted on the labels of the visible train slice of the same stream, applied to every sample.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode trainhalf_binning --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode trainhalf_binning --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
