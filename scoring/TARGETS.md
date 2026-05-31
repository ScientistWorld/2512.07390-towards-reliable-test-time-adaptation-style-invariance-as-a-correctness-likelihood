# Evaluation Targets

## Primary: cifar10c_gaussian_tent
Tests whether confidence estimates remain calibrated for a CIFAR-10 classifier adapting online to a severe corrupted target stream.
- **Metric**: `ece_percent` (lower is better)
- **Scored method**: `sicl`
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh`

## Constraint: cifar10c_gaussian_tent
The calibrated system must preserve the target classification task rather than lowering calibration error by destroying recognition performance.
- **Metric**: `accuracy_percent` (higher is better)
- **Scored method**: `sicl`
- **How to run**: `bash scripts/evaluate.sh` on the saved prediction artifact
