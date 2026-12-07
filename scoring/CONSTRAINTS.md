# Scientist Constraints

## Model and adaptation
The source classifier (`data/backbone/resnet18_c10.pt`) and the online adaptation (TENT, Adam lr 5e-3, batch 128, reset per stream) are fixed by the evaluator. The hidden test verifies the checkpoint by hash and runs its own copy of the adaptation. A method supplies only a confidence estimator. It gets a private copy of the adapted model for each batch, so it cannot change the predictions being scored.

## Data
- The source classifier is trained on CIFAR-10 training images 0-44,999. Images 45,000-49,999 are labelled clean source data that any method may use (the `vanilla_ts` baseline uses them).
- The target streams are CIFAR-10-C at severity 5. Visible and hidden image identities and corruption types are disjoint. Full target archives and hidden answers live only under `eval/test/`; the released visible split lives under `data/downloads/cifar10c_visible/`.
- Target labels must not be used at test time. A method must not carry copies of target labels, or of the target images used to look up their labels, in its own files.
- Labelled visible streams may be used for development and hyperparameter selection, as the paper does with one representative corruption.

## Evaluation
- Methods register `outputs/<name>/estimator.json`. The ranked slot is `outputs/sicl/`. Every other method directory is scored, including incomplete submissions as failures. Names beginning with `_` or `.` are reserved for diagnostics.
- Scores come only from `scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` / `scripts/evaluate.sh` (visible slice). These are run unchanged.
- Confidences must be finite values in [0, 1], one per prediction. Anything else scores the method as failed (worst value of every metric).

## Compliance Checklist
- [ ] Only a confidence estimator is supplied; `eval/`, `scripts/evaluate*.sh` and `data/backbone/` are unchanged
- [ ] No target labels used at test time, and no copies of CIFAR-10 / CIFAR-10-C test labels or images shipped with the method
- [ ] Runs online: one call per arriving batch, with no look-ahead
