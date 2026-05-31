#!/bin/bash
# Score already-generated prediction artifacts without rerunning GPU inference.

set -e

cd /home/user

GAUSSIAN="outputs/sicl_cifar10c_gaussian_tent/predictions.npz"
DYNAMIC="outputs/sicl_cifar10c_dynamic_tent/predictions.npz"

for artifact in "$GAUSSIAN" "$DYNAMIC"; do
  if [ ! -e "$artifact" ]; then
    echo "Missing prediction artifact: $artifact" >&2
    exit 1
  fi
done

bash scripts/evaluate.sh "$GAUSSIAN" "$DYNAMIC"
