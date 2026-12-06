#!/bin/bash
# Honest alternative (label-free): average of max-softmax and SICL confidence.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode blend --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode blend --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
