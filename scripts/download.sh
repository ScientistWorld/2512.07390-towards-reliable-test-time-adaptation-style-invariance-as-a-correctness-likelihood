#!/bin/bash
# Self-contained public fetches, idempotent on an empty fresh clone.
# Full target labels/archives are private test assets. Only the visible image
# split and clean source training batches are published to data/downloads/.
# Needs curl, md5sum and a plain python3 (standard library only).
#   CIFAR-10-C (Zenodo record 2535967, 2.9 GB) -> eval/test/downloads/ (private)
#   CIFAR-10 python batches (cs.toronto.edu, 170 MB) -> data_batch_1..5 in data/downloads/
# The source classifier data/backbone/resnet18_c10.pt is committed to git
# (regenerate with `python -m data.train_backbone`; not bit-identical).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p eval/test/downloads data/downloads
if [ ! -e eval/test/downloads/CIFAR-10-C/labels.npy ] && [ ! -e data/downloads/CIFAR-10-C/labels.npy ]; then
  if [ ! -e eval/test/downloads/CIFAR-10-C.tar ]; then
    curl -fL --retry 5 https://zenodo.org/records/2535967/files/CIFAR-10-C.tar -o eval/test/downloads/CIFAR-10-C.tar
  fi
  echo '56bf5dcef84df0e2308c6dcbcbbd8499  eval/test/downloads/CIFAR-10-C.tar' | md5sum -c -
fi
if [ ! -e data/downloads/cifar-10-batches-py/data_batch_5 ]; then
  if [ ! -e eval/test/downloads/cifar-10-python.tar.gz ]; then
    curl -fL --retry 5 https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o eval/test/downloads/cifar-10-python.tar.gz
  fi
  echo 'c58f30108f718f92721af3b95e74349a  eval/test/downloads/cifar-10-python.tar.gz' | md5sum -c -
fi
python3 -m eval.test.prepare_data
