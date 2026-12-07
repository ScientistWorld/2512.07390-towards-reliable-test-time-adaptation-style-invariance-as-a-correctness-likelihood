## Research Question

How can a deployed image classifier that adapts online to unlabeled, shifted test data produce reliable per-instance confidence estimates (the probability that each prediction is correct) while both its input distribution and its own parameters keep changing?

## Why It Matters

Test-time adaptation (TTA) updates a model on the unlabeled test stream itself, usually by minimising prediction entropy. This can recover accuracy under corruptions and domain shift, but it also tends to push the model toward overconfidence as adaptation continues. The model's softmax confidence then stops tracking how likely a prediction is to be right, and it gets worse the longer the stream runs. Static calibration fitted once (a single temperature, a fixed recalibration map) assumes a fixed model and a fixed distribution, and neither holds here. Without a reliable confidence, an adapted model cannot be trusted in settings where downstream decisions depend on knowing when a prediction is likely wrong.

## Success Criteria

A successful confidence estimator, applied to every online batch of an adapting classifier:

- gives calibrated correctness likelihoods over the whole stream (low cumulative expected calibration error);
- is informative per instance, ranking correct predictions above incorrect ones;
- uses no target labels, does not change the adapted model's predictions, and runs online, one batch at a time, as an inference-time module;
- holds up on corruption types and stream orders it has never seen, including streams whose corruption type changes over time.
