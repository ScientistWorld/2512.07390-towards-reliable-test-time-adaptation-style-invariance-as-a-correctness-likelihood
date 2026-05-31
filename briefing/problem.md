## Research Question

How can a deployed image classifier that adapts online to unlabeled, shifted test data produce reliable per-instance confidence estimates while its input distribution and model parameters are changing?

## Why It Matters

Test-time adaptation can recover accuracy under corruptions and domain shifts, but unreliable confidence makes the adapted model risky to deploy in settings where downstream decisions depend on knowing when predictions are likely wrong.

## Success Criteria

A successful solution lowers expected calibration error on corrupted test streams while preserving the adapted classifier's accuracy, uses no target labels, and remains usable as an online inference-time module.
