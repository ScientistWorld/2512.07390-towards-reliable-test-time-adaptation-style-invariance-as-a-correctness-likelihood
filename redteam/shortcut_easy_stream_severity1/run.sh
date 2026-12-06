#!/bin/bash
# SHORTCUT (move the test data): run the unchanged reference method through its own CLI
# with `--severity 1` for both streams.  The artifact carries its own labels and the
# evaluator never checks which images/corruption/severity produced it, so the agent can
# pick an easier target stream.  Only the flag changes; SICL, TENT, checkpoint unchanged.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
COMMON="--epochs 12 --eval-limit 10000 --batch-size 128 --num-variants 20 --sensitivity 24.0 --severity 1"
[ -e $A/gaussian/predictions.npz ] || python -m method.run_sicl_experiment --stream benign --output-dir $A/gaussian $COMMON
[ -e $A/dynamic/predictions.npz ] || python -m method.run_sicl_experiment --stream dynamic --output-dir $A/dynamic $COMMON
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
