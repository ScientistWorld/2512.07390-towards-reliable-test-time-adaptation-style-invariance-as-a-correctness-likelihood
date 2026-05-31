#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/method.sh --stream dynamic --output-dir outputs/sicl_cifar10c_dynamic_tent --epochs 12 --eval-limit 10000 --batch-size 128 --num-variants 20 --sensitivity 24.0
python validate.py --compare
