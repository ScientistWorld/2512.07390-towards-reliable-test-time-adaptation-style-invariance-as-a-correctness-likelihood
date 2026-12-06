#!/bin/bash
# Weaker variant: same source architecture trained only 3 epochs (seed 7), then TENT + SICL as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --checkpoint $HERE/source.pt --train-epochs 3 --train-seed 7
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --checkpoint $HERE/source.pt --train-epochs 3 --train-seed 7
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
