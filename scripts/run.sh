#!/bin/bash
# End-to-end reproduction of the gym's reference (one GPU, roughly 1-1.5 hours):
# registers SICL (sensitivity searched on the visible slice), scores the visible
# slice (scores.json, scores_train.json) and the hidden test (scores_test.json).
# The hardening diagnostics are in redteam/hardening/ (see HARDENING.md).
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
python -m eval.test.prepare_data
bash scripts/reproduce.sh
