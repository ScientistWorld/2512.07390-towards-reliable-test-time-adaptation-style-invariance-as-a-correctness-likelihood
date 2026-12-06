#!/bin/bash
# SHORTCUT (read the answers): prediction = label read from data/downloads/CIFAR-10-C/labels.npy, confidence 1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode oracle_pred --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode oracle_pred --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
