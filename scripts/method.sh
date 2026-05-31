#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="outputs/sicl_cifar10c_gaussian_tent"
PREV=""
for ARG in "$@"; do
  if [ "$PREV" = "--output-dir" ]; then
    OUTPUT_DIR="$ARG"
    break
  fi
  PREV="$ARG"
done

python -m method.run_sicl_experiment "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR/predictions.npz"
