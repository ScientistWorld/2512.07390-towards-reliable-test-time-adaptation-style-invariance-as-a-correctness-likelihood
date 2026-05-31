#!/bin/bash
# Score the reference confidence streams included in saved prediction artifacts.
#
# The baseline confidence streams use the same labels/logits artifact as the
# reproduced method, so this script is a convenience wrapper around the standard
# evaluator rather than a separate training entrypoint.

set -e

cd /home/user

if [ ! -e outputs/sicl_cifar10c_gaussian_tent/predictions.npz ]; then
  python -m method.run_sicl_experiment --num-variants 5 "$@"
fi

ARTIFACTS=(outputs/sicl_cifar10c_gaussian_tent/predictions.npz)
if [ -e outputs/sicl_cifar10c_dynamic_tent/predictions.npz ]; then
  ARTIFACTS+=(outputs/sicl_cifar10c_dynamic_tent/predictions.npz)
fi

bash scripts/evaluate.sh "${ARTIFACTS[@]}"
