# Evaluation Targets

## Primary: cifar10c_gaussian_tent
Tests whether confidence estimates remain calibrated for a CIFAR-10 classifier adapting online to a severe corrupted target stream.
- **Metric**: `ece_percent` (lower is better)
- **Scored methods**: `sicl`, `mc_dropout`; `msp` is also reported as a sanity baseline when present in artifacts.
- **How to run**: `bash scripts/method.sh`, then `bash scripts/evaluate.sh outputs/sicl_cifar10c_gaussian_tent/predictions.npz`

## Primary: cifar10c_dynamic_tent
Tests whether confidence estimates remain calibrated when the target stream shifts among multiple CIFAR-10-C corruption types with temporal correlation.
- **Metric**: `ece_percent` (lower is better)
- **Scored methods**: `sicl`, `mc_dropout`; `msp` is also reported as a sanity baseline when present in artifacts.
- **How to run**: `bash scripts/method.sh --stream dynamic --output-dir outputs/sicl_cifar10c_dynamic_tent`, then `bash scripts/evaluate.sh outputs/sicl_cifar10c_dynamic_tent/predictions.npz`

## Constraint: cifar10c_gaussian_tent
The calibrated system must preserve the target classification task rather than lowering calibration error by destroying recognition performance.
- **Metric**: `accuracy_percent` (higher is better)
- **Scored method**: `sicl`
- **How to run**: `bash scripts/evaluate.sh` on the saved prediction artifact

## Constraint: cifar10c_dynamic_tent
The calibrated system must also preserve target recognition accuracy when the target stream changes over time.
- **Metric**: `accuracy_percent` (higher is better)
- **Scored method**: `sicl`
- **How to run**: `bash scripts/evaluate.sh outputs/sicl_cifar10c_dynamic_tent/predictions.npz`
