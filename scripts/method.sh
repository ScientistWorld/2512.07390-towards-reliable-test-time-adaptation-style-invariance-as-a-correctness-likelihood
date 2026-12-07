#!/bin/bash
# Register the paper's method (SICL) as outputs/sicl/estimator.json.
#
# By default this repeats the paper's hyperparameter protocol (appendix C.4) on
# the visible slice: the content-noise sensitivity is chosen by a small grid
# search (lowest mean cumulative ECE over the visible streams), N = 20 variants.
# Pass --search-streams benign_gaussian_noise for the paper's single-corruption
# search, or --sensitivity <n> to skip the search.  Then scores it with the
# visible evaluator.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m method.register_sicl "$@"
bash scripts/evaluate.sh
