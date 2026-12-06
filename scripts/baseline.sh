#!/bin/bash
# Baselines (msp, mc_dropout, vanilla_ts) are owned by the evaluator: they are
# computed inside eval/ on the same adapted model and streams as every method
# and are always part of scoring/scores*.json.  This wrapper just runs the
# visible evaluator, which scores them (and any registered method).

set -euo pipefail

cd /home/user
bash scripts/evaluate.sh "$@"
