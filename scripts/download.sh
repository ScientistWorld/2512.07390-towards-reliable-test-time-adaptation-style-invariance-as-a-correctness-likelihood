#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 2.8 GB
# Estimated disk usage after extraction: 3.1 GB
#
# This portable script writes only to workspace-local paths so a fresh
# clone can recreate the required data without relying on machine-local caches.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py ]; then
  wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P data/downloads
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/CIFAR-10-C ]; then
  wget -nc https://zenodo.org/records/2535967/files/CIFAR-10-C.tar -P data/downloads
  tar -xf data/downloads/CIFAR-10-C.tar -C data/downloads
fi
