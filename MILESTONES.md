# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-07] - core_claim_plus (final hardening)
- Final gym: the hidden test runs confidence-estimator plugins itself, in a confined worker, on held-out streams. Visible and hidden streams use disjoint CIFAR-10-C image identities and corruption types. The evaluator owns the frozen ResNet-18, TENT (lr 5e-3), the predictions, the labels and the baselines (MSP, standard MC Dropout p = 0.3, Vanilla TS). Scoring is fail-closed.
- Hidden-test reference (deterministic; two isolated runs identical): SICL ECE 4.92 / 7.04 (benign / dynamic). MC Dropout gets 22.82 / 29.25 and Vanilla TS 20.74 / 26.71, so the paper's ordering holds by about 15-20 pp.
- Better variants (N = 40 over 3 seeds, N = 80, soft style likelihood) rank +1.65 to +2.32 above the reference; seed noise is at most 0.25. Weaker variants and every closed-form or label-lookup shortcut rank below it. See `HARDENING.md`.

### [2026-05-31 21:57] - core_claim_plus
- Final verification CPU rescore completed successfully and `python validate.py --compare` passed.
- Refreshed standard, train, and test score files now include cumulative online ECE plus aggregate ECE diagnostics.
- Confirmed `core_claim_plus`: SICL beats the MC Dropout reference on cumulative ECE for both Gaussian and dynamic CIFAR-10-C streams while preserving identical task accuracy within each artifact.

### [2026-05-31 21:53] - core_claim_plus
- Final verification is in progress from the previously reached `core_claim_plus` state.
- Tightened method-agnostic evaluation documentation and baseline packaging notes.
- Submitting a CPU-only scoring job to refresh `scores.json`, `scores_train.json`, and `scores_test.json` under the corrected cumulative online ECE contract.

### [2026-05-31 21:49] - method_runs
- Continuation audit found the evaluator was using whole-stream ECE while the paper reports cumulative online ECE.
- Updated `eval/metrics.py` so `ece_percent` now follows the paper's cumulative TTA metric and kept whole-stream ECE as `aggregate_ece_percent`.
- Submitted a CPU-only scoring job plan to rescore the existing Gaussian and dynamic artifacts.

### [2026-05-31 21:22] - core_claim_plus
- CPU scoring job completed successfully and wrote a combined `scoring/scores.json` for both selected experiments.
- Gaussian CIFAR-10-C/TENT: SICL ECE 4.74% versus MC Dropout 12.05%, with both at 71.58% accuracy.
- Dynamic CIFAR-10-C/TENT: SICL ECE 7.52% versus MC Dropout 12.93%, with both at 74.18% accuracy.
- Validation passed, including artifact-based evaluation and `eval/` separation from `method/`.

### [2026-05-31 21:21] - method_runs
- The refresh job produced a real Gaussian artifact and scores, then was killed by cluster reassignment before scoring the dynamic artifact.
- Added `scripts/score_existing.sh` so existing real artifacts can be combined and validated in a CPU-only job.
- Submitting a score-only job to write complete Gaussian plus dynamic `scores.json` before restoring a higher milestone.

### [2026-05-31 21:12] - method_runs
- Continuation audit reset the milestone one level below the previous claim.
- The method implementation is a real SICL reproduction, but `scoring/scores.json` is stale and currently contains only the dynamic-stream target.
- Submitting a refresh job to rerun the packaged reproduction and write combined Gaussian plus dynamic scores before restoring `core_claim`.

### [2026-05-31 21:07] - core_claim
- Implemented and ran the paper's SICL computation: shallow feature statistics, Gaussian style perturbation, prediction-consistency correctness likelihood, and content-perturbation relaxation.
- Reproduced the minimum core claim on CIFAR-10-C/TENT with a compact CIFAR ResNet: SICL reached paper-scale ECE on Gaussian noise and beat MC Dropout on the dynamic stream while preserving target accuracy.
- Packaged artifact-based evaluation so `eval/` reads saved predictions and remains independent of `method/`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
