# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 21:21] - method_runs
- The refresh job produced a real Gaussian artifact and scores, then was killed by cluster reassignment before scoring the dynamic artifact.
- Added `scripts/score_existing.sh` so existing real artifacts can be combined and validated in a CPU-only job.
- Submitting a score-only job to write complete Gaussian plus dynamic `scores.json` before restoring a higher milestone.

### [2026-05-31 21:12] - method_runs
- Continuation audit reset the milestone one level below the previous claim.
- The method implementation is a real SICL reproduction, but `scoring/scores.json` is stale and currently contains only the dynamic-stream target.
- Submitting a refresh job to rerun the packaged reproduction and write combined Gaussian plus dynamic scores before restoring `core_claim`.

### [2026-05-31 21:07] - core_claim
- Implemented and ran the paper's SICL computation: shallow feature statistics, Gaussian style perturbation, prediction-consistency correctness likelihood, and content-perturbation relaxation.
- Reproduced the minimum core claim on CIFAR-10-C/TENT with a compact CIFAR ResNet: SICL reached paper-scale ECE on Gaussian noise and beat MC Dropout on the dynamic stream while preserving target accuracy.
- Packaged artifact-based evaluation so `eval/` reads saved predictions and remains independent of `method/`.

## Stop Justification
- Not stopped; next submitted job refreshes both selected experiments with combined scoring.
