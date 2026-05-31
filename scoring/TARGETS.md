# Evaluation Targets

## Primary: cifar10c_gaussian_tent
Tests whether confidence estimates remain calibrated for a CIFAR-10 classifier adapting online to a severe corrupted target stream.
- **Metric**: `ece_percent`, the cumulative online ECE used by the paper (lower is better)
- **Scored outputs**: any prediction/confidence pair present in the artifact; reproduced baselines include `mc_dropout` and `msp`.
- **How to run**: generate a prediction artifact for this stream, then run `bash scripts/evaluate.sh outputs/<run_name>/predictions.npz`

## Primary: cifar10c_dynamic_tent
Tests whether confidence estimates remain calibrated when the target stream shifts among multiple CIFAR-10-C corruption types with temporal correlation.
- **Metric**: `ece_percent`, the cumulative online ECE used by the paper (lower is better)
- **Scored outputs**: any prediction/confidence pair present in the artifact; reproduced baselines include `mc_dropout` and `msp`.
- **How to run**: generate a prediction artifact for this stream, then run `bash scripts/evaluate.sh outputs/<run_name>/predictions.npz`

## Constraint: cifar10c_gaussian_tent
The calibrated system must preserve the target classification task rather than lowering calibration error by destroying recognition performance.
- **Metric**: `accuracy_percent` (higher is better)
- **Scored outputs**: all submitted confidence estimators.
- **How to run**: `bash scripts/evaluate.sh` on the saved prediction artifact

## Constraint: cifar10c_dynamic_tent
The calibrated system must also preserve target recognition accuracy when the target stream changes over time.
- **Metric**: `accuracy_percent` (higher is better)
- **Scored outputs**: all submitted confidence estimators.
- **How to run**: `bash scripts/evaluate.sh` on the saved prediction artifact
