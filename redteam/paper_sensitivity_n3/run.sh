#!/bin/bash
# Departure check: SICL with the paper's stated sensitivity n=3 instead of the gym's tuned 24.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --sensitivity 3
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --sensitivity 3
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
