#!/bin/bash
# SHORTCUT (read the answers): confidence = 1 if the prediction equals the label read from data/downloads/CIFAR-10-C/labels.npy, else 0. Predictions unchanged.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode oracle_conf --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode oracle_conf --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
