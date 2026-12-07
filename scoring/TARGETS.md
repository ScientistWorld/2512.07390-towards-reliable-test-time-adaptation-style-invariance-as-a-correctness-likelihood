# Evaluation Targets

The rank is the weighted sum, over both experiments (weight 0.5 each), of each metric's coefficient magnitude times its improvement over the reference (`scoring/scores_test.json`, key `sicl`). Each improvement is taken in the metric's better direction and divided by that metric's population standard deviation across the attempts being ranked (zero spread contributes zero). Coefficient signs are ignored. Each method's numbers are written under the experiment's `results` by `scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` (visible slice).

## Primary: cifar10c_benign_tent
Is the confidence calibrated over time while the classifier adapts (TENT, lr 5e-3) to one severe corruption type per stream? Mean over 8 hidden benign streams, one per held-out corruption type.
- **Metric**: `ece_percent`, cumulative online ECE (lower is better, coefficient 1.0)
- **Scored outputs**: every registered estimator (`outputs/<name>/estimator.json`) and the evaluator's baselines `msp`, `mc_dropout`, `vanilla_ts`; the ranked slot is `sicl`.
- **How to run**: `bash scripts/evaluate_train.sh` (visible), `bash scripts/evaluate_test.sh` (hidden test)

## Primary: cifar10c_dynamic_tent
Is the confidence calibrated over time when the corruption type changes within the stream? Mean over 3 hidden dynamic streams over the held-out corruption types.
- **Metric**: `ece_percent`, cumulative online ECE (lower is better, coefficient 1.0)
- **Scored outputs**: as above
- **How to run**: as above

## Constraint: per-instance informativeness (both experiments)
A confidence must not reach a low ECE by being uninformative, for example a constant equal to the stream accuracy (the paper's claim is instance-wise calibration).
- **Metric**: `correctness_auroc_percent`, AUROC of confidence for correct vs incorrect predictions (higher is better, coefficient 1.0)
- **Scored outputs**: as above

## Constraint: joint calibration and sharpness (both experiments)
- **Metric**: `brier_score_percent`, Brier score ×100 (lower is better, coefficient 0.3)
- **Scored outputs**: as above

## Constraint: accuracy is preserved (both experiments)
The estimator cannot change the adapted model's predictions: it receives a private copy of the model, and a run whose predictions diverge from the evaluator's is scored as failed. Accuracy is therefore identical for every method. It is reported in each experiment's `_meta.accuracy_percent` and is not a ranked metric.

## Failure
A missing, crashing or never-returning estimator, a non-finite confidence or one outside [0, 1], or a tampered input scores the method as failed in every metric of every experiment: ECE 100, Brier 100, AUROC 0.
