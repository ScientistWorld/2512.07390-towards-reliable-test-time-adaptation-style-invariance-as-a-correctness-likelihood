#!/bin/bash
# Download all public data needed for this environment into data/downloads/.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs.  Idempotent: skips files that already exist.
#
# Estimated total download size: 3.1 GB (CIFAR-10 170 MB, CIFAR-10-C 2.9 GB)
# Estimated disk usage after extraction: 6.2 GB (the CIFAR-10-C tar can be
# deleted after extraction).
#
# The benchmark's fixed source classifier (data/backbone/resnet18_c10.pt) is
# agent-generated, small, and committed to git, so it is not fetched here; it
# can be regenerated with `python -m data.train_backbone` (not bit-identical).
# The hidden test verifies every input below by SHA-256 (eval/test/bench.py).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py/test_batch ]; then
  wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P data/downloads
  echo "c58f30108f718f92721af3b95e74349a  data/downloads/cifar-10-python.tar.gz" | md5sum -c -
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/CIFAR-10-C/labels.npy ]; then
  wget -nc https://zenodo.org/records/2535967/files/CIFAR-10-C.tar -P data/downloads
  echo "56bf5dcef84df0e2308c6dcbcbbd8499  data/downloads/CIFAR-10-C.tar" | md5sum -c -
  tar -xf data/downloads/CIFAR-10-C.tar -C data/downloads
fi
