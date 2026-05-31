# Progress

## What Works

- Paper analysis is complete for the core claim.
- CIFAR-10-C has been downloaded into `data/downloads/` and CIFAR-10 is available through the local data link.
- Implemented method code for source training, TENT adaptation, MC Dropout confidence, and SICL confidence.
- Implemented evaluation code that reads saved predictions and writes `scoring/scores.json`.
- Continuation audit confirmed the method code contains the paper's actual SICL computation rather than a surrogate, and `eval/` does not import from `method/`.

## Results

- No reproduced scores yet. The next submitted GPU job will train and evaluate the first core-claim experiment.

## Remaining

- Run the GPU job.
- Inspect `scoring/scores.json` and compare with `scoring/reference.json`.
- If the source model is too weak or SICL does not beat MC Dropout, adjust training scale/hyperparameters and resubmit.

## Issues

- The shared dataset directory was read-only for CIFAR-10-C, so the archive was downloaded into workspace-local `data/downloads/`. `scripts/download.sh` remains portable and can fetch both CIFAR-10 and CIFAR-10-C on a fresh clone.

## Deviations from Paper

- The paper evaluates ResNet-50/101 and ViT backbones trained for CIFAR/ImageNet corruption benchmarks. This initial reproduction uses a compact CIFAR ResNet trained from scratch to fit the available budget while preserving the TTA procedure and the SICL computation.
- The paper averages over all 15 CIFAR-10-C corruptions and multiple TTA methods. This first target uses the Gaussian-noise severity-5 slice with TENT, which is directly reported in the supplementary table and is sufficient for a minimum core-claim test if the method works.
