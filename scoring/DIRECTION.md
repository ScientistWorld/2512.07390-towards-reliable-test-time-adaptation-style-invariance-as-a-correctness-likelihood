# Research Direction

## Research Problem
The benchmark concerns uncertainty calibration for classifiers that adapt online, by test-time entropy minimisation, to unlabeled and severely corrupted image streams. Under this adaptation the classifier grows overconfident and its accuracy drifts as the stream goes on. The scientific question is how to estimate a per-instance correctness likelihood when both the inputs and the model parameters are changing.

## Core Contribution
Work should improve inference-time correctness-likelihood estimation for an adapting classifier without target labels. That means better calibration over time (cumulative ECE) and better per-instance discrimination of correct from incorrect predictions (AUROC, Brier) on corruption types and stream orders not seen during development.

## Approach Scope
- A method may compute anything it wants from the adapted model copy, the current batch, the predictions, its own state carried across batches of a stream, and the fixed source checkpoint.
- It may use labelled clean source data (CIFAR-10 training images 45,000-49,999).
- It may use the labelled visible streams for design and hyperparameter selection.
- It must run online, batch by batch.

## Out of Bounds
- Using target labels at test time, or carrying copies of CIFAR-10 / CIFAR-10-C test labels or images (e.g. a hash-to-label table) in the method's files.
- Changing the source classifier, the adaptation, the streams or the evaluator.
- Confidence that is uninformative per instance (constant or time-only). The AUROC and Brier terms penalise it, and it is not a contribution.
