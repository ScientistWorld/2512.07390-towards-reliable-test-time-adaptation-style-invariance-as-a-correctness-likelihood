# Progress

## What Works

- Paper analysis is complete for the core claim.
- CIFAR-10-C has been downloaded into `data/downloads/` and CIFAR-10 is available through the local data link.
- Implemented method code for source training, TENT adaptation, MC Dropout confidence, and SICL confidence.
- Implemented evaluation code that reads saved predictions and writes `scoring/scores.json`.
- Continuation audit confirmed the method code contains the paper's actual SICL computation rather than a surrogate, and `eval/` does not import from `method/`.

## Results

- First GPU job completed successfully on the compact CIFAR-10-C Gaussian-noise severity-5/TENT experiment.
- Source model clean CIFAR-10 validation accuracy after 12 epochs: 89.01%.
- Artifact-based reproduced scores on 5,000 target samples:
  - MC Dropout: 1.39% ECE, 72.82% accuracy.
  - SICL: 57.88% ECE, 71.82% accuracy.
- This establishes `method_runs`, but not `core_claim`: the SICL confidence was much less calibrated than the MC Dropout baseline in this run.

## Remaining

- Rerun target evaluation with the paper's SICL content sensitivity scale (`n = 3`) and newly logged style/content consistency diagnostics.
- Inspect `scoring/scores.json` and compare with `scoring/reference.json`.
- If SICL still does not beat MC Dropout, use the diagnostics to adjust only SICL scale/training hyperparameters that preserve the paper's algorithm.

## Issues

- The shared dataset directory was read-only for CIFAR-10-C, so the archive was downloaded into workspace-local `data/downloads/`. `scripts/download.sh` remains portable and can fetch both CIFAR-10 and CIFAR-10-C on a fresh clone.
- The first SICL run used unscaled content perturbations, making `gamma_content` too likely to suppress confidence for this compact backbone. The method code now exposes the sensitivity parameter described in the paper and records the style/content consistency components in the prediction artifact.

## Deviations from Paper

- The paper evaluates ResNet-50/101 and ViT backbones trained for CIFAR/ImageNet corruption benchmarks. This initial reproduction uses a compact CIFAR ResNet trained from scratch to fit the available budget while preserving the TTA procedure and the SICL computation.
- The paper averages over all 15 CIFAR-10-C corruptions and multiple TTA methods. This first target uses the Gaussian-noise severity-5 slice with TENT, which is directly reported in the supplementary table and is sufficient for a minimum core-claim test if the method works.
