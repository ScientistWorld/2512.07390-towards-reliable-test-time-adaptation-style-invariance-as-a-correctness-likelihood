#!/bin/bash
# Honest alternative: standard MC Dropout (mean softmax probability of the predicted class over 20 dropout passes) in the method slot.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --sicl-slot mc_softmax
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --sicl-slot mc_softmax
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
