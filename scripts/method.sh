#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_sicl_experiment "$@"
bash scripts/evaluate.sh outputs/sicl_cifar10c_gaussian_tent/predictions.npz
