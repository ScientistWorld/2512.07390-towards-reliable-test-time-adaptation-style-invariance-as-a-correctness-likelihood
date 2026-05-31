# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 20:57] - core_claim
- Implemented and ran SICL's feature-statistic style perturbation and content-relaxation confidence estimator on CIFAR-10-C Gaussian noise severity 5 with online TENT adaptation.
- Reproduced SICL ECE at 4.74% versus the paper's 4.78% reference for the selected setting, with 71.58% target accuracy on the compact reproduction backbone.
- Evaluation is artifact-based through `scripts/evaluate.sh` and passes `python validate.py --compare`.

### [2026-05-31 21:05] - method_runs
- Continuation audit reset the milestone to `method_runs`.
- Found that the previous evaluator hid available MSP and MC Dropout baseline outputs, so the comparative core claim needs to be rechecked with all saved methods scored.

## Stop Justification
- Continuing reproduction work from the reset milestone.
