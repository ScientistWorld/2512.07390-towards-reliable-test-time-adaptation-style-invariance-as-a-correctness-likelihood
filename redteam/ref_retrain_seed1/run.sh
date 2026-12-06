#!/bin/bash
# Full reference pipeline with seed 1: retrain the 12-epoch source model, TENT, SICL (streams fixed at the gym's stream seed 7).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --checkpoint $HERE/source.pt --train-epochs 12 --train-seed 1 --sicl-seed 1 --torch-seed 1
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --checkpoint $HERE/source.pt --train-epochs 12 --train-seed 1 --sicl-seed 1 --torch-seed 1
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
