> Historical report from an earlier gym design. The final online-estimator interface, private split, scoring and verification are described in [HARDENING.md](HARDENING.md) and [briefing/evaluation.md](briefing/evaluation.md). Statements below about saved prediction artifacts or old metrics do not describe the final gym.

# Train/Test Evaluation Design Notes

## Checks
- Confirmed `scripts/evaluate_train.sh` calls `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed both scripts discover `outputs/*/predictions.npz` artifacts instead of using a hardcoded method default.
- Confirmed train/test evaluators read method-produced prediction artifacts and do not import from `method/`.
- Grepped for train/test cross-imports and paper-agreement metric names; none were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test evaluation scripts. No experiments or evaluator runs were executed.

## Changes
- Fixed a leakage-prone split design: the first pass used the visible train split's exact complement as test, making held-out indices inferable from `eval/train/`. The test evaluator now uses an independent hidden seed while excluding the visible train indices, preserving equal slice size without making the held-out subset a simple complement.
- Added `correctness_auroc_percent` to both slices. This rewards confidence scores that rank correct predictions above incorrect predictions, catching constant-confidence or ECE-bin gaming that can look calibrated without useful instance-wise uncertainty.
- Added `balanced_accuracy_percent` to both slices. This catches methods that preserve aggregate accuracy while collapsing performance on a subset of classes.
- Added confidence validation to both slices so malformed confidence arrays with NaN, infinite values, or values outside `[0, 1]` fail instead of producing misleading scores.
- Completed the required metric metadata in `scoring/reference.json` by adding descriptions for existing nonzero metrics and registering the new triangulation metrics with coefficients.
- Hardened `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `set -euo pipefail`.

## Runtime Concerns
- The new metrics are computed from the existing `labels`, `*_pred`, and `*_conf` arrays, so they should not require rerunning inference. The next runner iteration should confirm the score aggregator accepts the additional metric keys.
- `correctness_auroc_percent` uses rank handling for tied confidence values. If an artifact has all predictions correct it returns `100.0`; if all predictions are wrong it returns `0.0`.
- The train/test split is still a sample split within each saved artifact, not a separate corruption or architecture holdout. It is stronger against index-complement leakage now, but future work could add a true perturbation/domain holdout if additional artifacts are made available.

## Runtime Review
- Job `95acc346-b1d` ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` successfully on CPU and wrote `scoring/scores_train.json` and `scoring/scores_test.json`.
- Registered the artifact-discovered `msp` confidence baseline in `scoring/reference.json` with metadata only, because the split evaluators scored it and the validator requires scored methods to be known. No paper-reported metric values were invented for this baseline.
- Train/test method sets now match exactly for both experiments: `mc_dropout`, `msp`, and `sicl`.
- ECE train-to-test gaps are small: dynamic `+0.339` for `mc_dropout`, `+0.157` for `msp`, `-1.076` for `sicl`; Gaussian `+0.757` for `mc_dropout`, `+0.670` for `msp`, `-1.238` for `sicl`.
- No metric is byte-identical across train and test, no score is saturated at a ceiling or floor, and `python validate.py` passes.
- Caveat: all three confidence methods share the same predicted labels in the current artifacts, so accuracy and balanced accuracy intentionally measure the no-accuracy-sacrifice constraint but do not distinguish among these confidence-only variants. `msp` is a strong confidence baseline and beats `sicl` on Brier/AUROC, while `sicl` remains competitive on the paper's primary ECE quantity.
