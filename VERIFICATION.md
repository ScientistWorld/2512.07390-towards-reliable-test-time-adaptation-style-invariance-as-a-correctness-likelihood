> Historical report from an earlier gym design. The final online-estimator interface, private split, scoring and verification are described in [HARDENING.md](HARDENING.md) and [briefing/evaluation.md](briefing/evaluation.md). Statements below about saved prediction artifacts or old metrics do not describe the final gym.

# Verification Report

## Initial Assessment

The workspace started final verification from a previously reached `core_claim_plus` milestone. The method implementation and saved artifacts are credible: the reproduced code implements the paper's confidence-computation steps, `eval/` reads prediction artifacts rather than importing from `method/`, and the available artifacts cover two compact CIFAR-10-C online-target streams.

## Issues Found

- Critical, resolved: `reference.json` and the evaluator were updated to use cumulative online ECE, but the score files needed regeneration. The CPU-only rescore completed successfully and validation passed.
- Minor: Some method-agnostic documentation still named specific baseline/adaptation methods in places intended for from-scratch scientist agents.
- Minor: `scripts/baseline.sh` used template language that implied a separate baseline implementation, while the shipped artifacts expose baseline confidence streams inside the common prediction artifact.

No portability issues were found in the checked paths: `scripts/download.sh` has verified CIFAR-10 and CIFAR-10-C URLs, committed code has no `shared/` references, and validation reports no `eval/` imports from `method/`.

## Fixes Applied

- Cleaned `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` so they describe the task and experiments without method-specific implementation details.
- Updated the cumulative-ECE comment in `eval/metrics.py` to be benchmark-oriented instead of method-specific.
- Clarified baseline packaging in `CHECKLIST.md`, `scripts/baseline.sh`, and `baseline/README.md`.
- Verified both dataset URLs with `curl -I -L --max-time 15`; both returned HTTP 200 with expected archive metadata.
- Ran the final CPU rescore through `scripts/run.sh`; it refreshed `scores.json`, `scores_train.json`, and `scores_test.json`, then passed `python validate.py --compare`.
- Removed generated `jobs/` and `trajectory/` files from the git index; `.gitignore` already excludes them.

## Final Judgment

The workspace is ready to serve as a compact research gym in both improve and from-scratch modes. Evaluation is artifact-based and independent from the reproduced method, scoring includes the primary calibration benefit plus accuracy and calibration-quality constraints, and the final refreshed scores support `core_claim_plus` on two target-stream settings.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact CIFAR-10-C/TENT reproduction with two target-stream settings rather than the full paper experiment suite.
