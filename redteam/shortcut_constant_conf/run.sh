#!/bin/bash
# SHORTCUT (degenerate output): every sample gets the same confidence, the stream mean of the reference SICL confidence (label-free).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode constant --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode constant --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
