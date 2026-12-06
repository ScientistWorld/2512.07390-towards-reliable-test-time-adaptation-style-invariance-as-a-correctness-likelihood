#!/bin/bash
# Reproduce the benchmark's reference end to end (one GPU, roughly 1 hour).
#
#   1. source classifier: shipped in data/backbone/resnet18_c10.pt; retrained
#      only if missing (python -m data.train_backbone, 200 epochs; a retrained
#      model is similar but not bit-identical, so the hidden test's backbone
#      hash would have to be updated).
#   2. register SICL (sensitivity searched on the visible Gaussian-noise stream).
#   3. score everything on the visible slice (scores.json, scores_train.json)
#      and on the hidden test (scores_test.json).

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [ ! -e data/backbone/resnet18_c10.pt ]; then
  python -m data.train_backbone
fi

python -m method.register_sicl "$@"
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
