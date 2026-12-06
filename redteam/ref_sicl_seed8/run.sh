#!/bin/bash
# Reference SICL, same checkpoint and same target streams, SICL/MC-dropout noise seed 8 (seed spread).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --sicl-seed 8 --torch-seed 8
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --sicl-seed 8 --torch-seed 8
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
