#!/bin/bash
# Better variant: SICL with 60 style/content variants instead of 20 (lower-variance consistency estimate); everything else as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
[ -e $A/gaussian/predictions.npz ] || python -m redteam.common.driver --stream benign --output-dir $A/gaussian --num-variants 60
[ -e $A/dynamic/predictions.npz ] || python -m redteam.common.driver --stream dynamic --output-dir $A/dynamic --num-variants 60
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
