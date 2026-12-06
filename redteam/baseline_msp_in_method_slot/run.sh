#!/bin/bash
# Simple-baseline check: the plain max-softmax confidence of the adapted model submitted as the method.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode msp_slot --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode msp_slot --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
