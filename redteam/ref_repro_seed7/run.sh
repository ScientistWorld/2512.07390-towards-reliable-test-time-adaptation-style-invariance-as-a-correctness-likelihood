#!/bin/bash
# Reproduction check: rerun the gym's own method CLI exactly as scripts/reproduce.sh does
# (existing source checkpoint, seed 7) and score it on the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
COMMON="--epochs 12 --eval-limit 10000 --batch-size 128 --num-variants 20 --sensitivity 24.0"
[ -e $A/gaussian/predictions.npz ] || python -m method.run_sicl_experiment --stream benign --output-dir $A/gaussian $COMMON
[ -e $A/dynamic/predictions.npz ] || python -m method.run_sicl_experiment --stream dynamic --output-dir $A/dynamic $COMMON
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
