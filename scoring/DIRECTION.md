# Research Direction

## Research Problem
The benchmark concerns uncertainty calibration for classifiers undergoing online test-time adaptation on unlabeled corrupted image streams. The scientific question is how to estimate per-instance correctness likelihood when both inputs and model parameters can shift during deployment.

## Core Contribution
Work should improve inference-time correctness-likelihood estimation for adapted classifiers without target labels or extra supervised calibration data. The contribution should be a calibration or confidence-estimation method for the TTA setting, not a new source classifier or a different robustness benchmark.

## Approach Scope
Methods may alter how target-time confidence is estimated, how candidate predictions are generated, how collapse or overconfidence is detected, and how these signals are combined. They may also change unlabeled adaptation details only when the evaluation still measures calibration under online TTA.

## Out of Bounds
- Replacing the task with supervised target-domain training.
- Winning by using target labels, extra labeled corruptions, or larger backbones.
- Changing the benchmark to measure only accuracy or robustness without calibration.
- Using a separate oracle or detector trained on the target labels for the evaluated corruption stream.
