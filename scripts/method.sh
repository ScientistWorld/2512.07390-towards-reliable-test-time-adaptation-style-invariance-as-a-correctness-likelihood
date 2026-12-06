#!/bin/bash
# Register the paper's method (SICL) as outputs/sicl/estimator.json.
#
# By default this repeats the paper's hyperparameter protocol: the content-noise
# sensitivity is chosen by a small grid search on the visible Gaussian-noise
# stream (paper appendix C.4), N = 20 variants.  Pass --sensitivity <n> to skip
# the search.  Then scores it with the visible evaluator.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m method.register_sicl "$@"
bash scripts/evaluate.sh
