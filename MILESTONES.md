# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 21:07] - core_claim
- Implemented and ran the paper's SICL computation: shallow feature statistics, Gaussian style perturbation, prediction-consistency correctness likelihood, and content-perturbation relaxation.
- Reproduced the minimum core claim on CIFAR-10-C/TENT with a compact CIFAR ResNet: SICL reached paper-scale ECE on Gaussian noise and beat MC Dropout on the dynamic stream while preserving target accuracy.
- Packaged artifact-based evaluation so `eval/` reads saved predictions and remains independent of `method/`.

## Stop Justification
- Not stopped; next submitted job refreshes both selected experiments with combined scoring.
