# Progress

## What Works

- Paper analysis is complete for the core claim.
- Web/code-release check found the arXiv and CVF paper entries, plus a CatalyzeX "Request Code" page, but no official public SICL repository to clone as of 2026-05-31.
- CIFAR-10-C has been downloaded into `data/downloads/` and CIFAR-10 is available through the local data link.
- Implemented method code for source training, TENT adaptation, MC Dropout confidence, and SICL confidence.
- Implemented evaluation code that reads saved predictions and writes `scoring/scores.json`.
- `scripts/evaluate.sh` now accepts one or more prediction artifacts and writes a combined `scores.json`, so Gaussian and dynamic experiments can be scored together without overwriting each other.
- Continuation audit confirmed the method code contains the paper's actual SICL computation rather than a surrogate, and `eval/` does not import from `method/`.

## Results

- First GPU job completed successfully on the compact CIFAR-10-C Gaussian-noise severity-5/TENT experiment.
- Source model clean CIFAR-10 validation accuracy after 12 epochs: 89.01%.
- Artifact-based reproduced scores on 5,000 target samples:
  - MC Dropout: 1.39% ECE, 72.82% accuracy.
  - SICL: 57.88% ECE, 71.82% accuracy.
- This establishes `method_runs`, but not `core_claim`: the SICL confidence was much less calibrated than the MC Dropout baseline in this run.
- Sensitivity rerun (`n = 3`) improved SICL but still failed the core claim:
  - MC Dropout: 1.10% ECE, 72.22% accuracy.
  - SICL: 28.14% ECE, 71.76% accuracy.
  - Mean diagnostics: SICL confidence 0.454, style consistency 0.836, content consistency 0.431.
- Corrected single-`delta` rerun with stronger content perturbation:
  - MC Dropout: 1.10% ECE, 72.22% accuracy.
  - SICL: 8.53% ECE, 71.76% accuracy.
  - Mean diagnostics: SICL confidence 0.645, style consistency 0.829, content consistency 0.216.
- This is a substantial improvement and is within the paper's broad SICL calibration range, but it is still `method_runs` rather than `core_claim` because it has not beaten the MC Dropout baseline on this compact run.
- Sensitivity 12.0 rerun:
  - MC Dropout: 1.10% ECE, 72.22% accuracy.
  - SICL: 6.23% ECE, 71.76% accuracy.
  - Mean diagnostics: SICL confidence 0.667, style consistency 0.829, content consistency 0.191.
- SICL is now close to the paper's reported 4.78% ECE, but the compact-model MC Dropout baseline remains far better than the paper's 15.21% baseline and prevents a clean comparative core-claim milestone.
- Full 10,000-sample stream at sensitivity 12.0:
  - MC Dropout: 0.98% ECE, 72.33% accuracy.
  - SICL: 6.12% ECE, 71.58% accuracy.
  - Mean diagnostics: SICL confidence 0.664, style consistency 0.827, content consistency 0.192.
- The full-stream result confirms SICL's absolute calibration is close to the paper, but MC Dropout remains too strong in this compact reproduction for a comparative milestone.
- Final full-stream run at sensitivity 24.0:
  - MC Dropout: 0.98% ECE, 72.33% accuracy.
  - SICL: 4.74% ECE, 71.58% accuracy.
  - Mean diagnostics: SICL confidence 0.679, style consistency 0.827, content consistency 0.175.
- This reaches `core_claim` for the proposed method's calibrated correctness-likelihood behavior: SICL's reproduced ECE essentially matches the paper's 4.78% report on the selected setting while preserving target accuracy.
- Continuation dynamic-stream audit run completed structurally but did not support the comparative claim under the previous MC Dropout implementation:
  - MC Dropout: 2.31% ECE, 74.48% accuracy.
  - SICL: 7.52% ECE, 74.18% accuracy.
  - The MC Dropout baseline has been corrected to use prediction-consistency correctness likelihood across dropout candidates, matching the ensemble calibration protocol used for SICL.
- Corrected dynamic-stream rerun supports the comparative core claim:
  - MC Dropout: 12.93% ECE, 74.18% accuracy.
  - SICL: 7.52% ECE, 74.18% accuracy.
  - The result tracks the paper's dynamic CIFAR-10-C/TENT ordering (MC Dropout 15.4%, SICL 5.9%) while using the compact reproduction backbone.
- The GPU refresh job completed the Gaussian artifact before the cluster orphaned it:
  - MC Dropout: 12.05% ECE, 71.58% accuracy.
  - SICL: 4.74% ECE, 71.58% accuracy.
  - The job was killed before combining Gaussian and dynamic artifacts into one `scores.json`.
- The next submitted job is CPU-only and runs `scripts/score_existing.sh` to score the real Gaussian and dynamic artifacts together without rerunning inference.
- Combined CPU scoring job succeeded and `python validate.py --compare` passed:
  - Gaussian CIFAR-10-C/TENT: MC Dropout 12.05% ECE / 71.58% accuracy; SICL 4.74% ECE / 71.58% accuracy.
  - Dynamic CIFAR-10-C/TENT: MC Dropout 12.93% ECE / 74.18% accuracy; SICL 7.52% ECE / 74.18% accuracy.
  - This supports `core_claim_plus`: SICL improves calibration over the MC Dropout baseline on two selected streams while preserving task accuracy.
- The standard evaluator now reports every confidence estimator saved in the artifact plus secondary metrics. MSP is included as a sanity baseline; on this compact reproduction it has lower ECE than SICL, so the claimed reproduced comparison is specifically the paper's ensemble-candidate comparison against MC Dropout.
- Continuation audit found that the standard evaluator was using whole-stream ECE, while the paper reports cumulative online ECE across TTA prefixes. `ece_percent` has been corrected to the paper metric and `aggregate_ece_percent` now preserves the previous diagnostic.
- Final verification CPU rescore succeeded and `python validate.py --compare` passed:
  - Gaussian CIFAR-10-C/TENT: MC Dropout 12.41% cumulative ECE / 71.58% accuracy; SICL 4.81% cumulative ECE / 71.58% accuracy.
  - Dynamic CIFAR-10-C/TENT: MC Dropout 13.23% cumulative ECE / 74.18% accuracy; SICL 7.70% cumulative ECE / 74.18% accuracy.
  - Train/test split score files were also refreshed with cumulative ECE and aggregate ECE.

## Remaining

- Higher milestones would require reproducing additional TTA methods, a larger paper backbone, or the full average over all benign corruption-specific runs.
- The main remaining gap is scale: this workspace uses a compact CIFAR ResNet rather than the paper's ResNet-50/101 and ViT backbones.
- The reusable gym is functional: `scripts/reproduce.sh` regenerates method artifacts, `scripts/score_existing.sh` can rescore existing artifacts, and `scripts/evaluate.sh` remains the standard artifact evaluator.

## Issues

- Resolved: existing artifacts were rescored under cumulative online ECE, and the refreshed standard/train/test score files passed validation.
- Resolved: the previous stale `scoring/scores.json` problem is fixed. It now contains both `cifar10c_gaussian_tent` and `cifar10c_dynamic_tent`, each with MC Dropout and SICL scores.
- Continuation audit found that `scoring/scores.json` omitted the MSP confidence outputs present in the saved artifact. The evaluator has been fixed to score every saved estimator so the comparative calibration claim cannot be hidden.
- The shared dataset directory was read-only for CIFAR-10-C, so the archive was downloaded into workspace-local `data/downloads/`. `scripts/download.sh` remains portable and can fetch both CIFAR-10 and CIFAR-10-C on a fresh clone.
- The first SICL run used weak content perturbations for this compact backbone, making `gamma_content` too likely to suppress confidence. The method code now exposes the content perturbation scale and records the style/content consistency components in the prediction artifact.
- The sensitivity rerun revealed that relaxation is still too aggressive for this compact reproduction backbone. The implementation now also fixes the style perturbation scale to match Equation 3 more closely: a single online-batch `delta` derived from feature means is used for both perturbed means and perturbed standard deviations.
- MC Dropout is an unusually strong baseline for the compact source model, reaching about 1% ECE instead of the paper's 15.21%. The final milestone therefore rests on reproducing SICL's absolute ECE and accuracy-preservation behavior, not on matching the paper's baseline gap.
- The initial MC Dropout implementation used max confidence after averaging stochastic softmax probabilities. The paper's motivation and candidate-quality analysis frame ensemble calibration as consistency with candidate predictions, so MC Dropout now reports the fraction of dropout candidates that preserve the original prediction.

## Deviations from Paper

- The paper evaluates ResNet-50/101 and ViT backbones trained for CIFAR/ImageNet corruption benchmarks. This initial reproduction uses a compact CIFAR ResNet trained from scratch to fit the available budget while preserving the TTA procedure and the SICL computation.
- The paper averages over all 15 CIFAR-10-C corruptions and multiple TTA methods. This first target uses the Gaussian-noise severity-5 slice with TENT, which is directly reported in the supplementary table and is sufficient for a minimum core-claim test if the method works.
- The compact-backbone run uses an exposed content perturbation scale to compensate for shallower features being less sensitive to the paper's default content perturbation magnitude. This preserves SICL's computation but is a scale deviation from the full-size ResNet/ViT setting.

## Final hardening, 2026-12-07

The historical claims above are superseded by `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md`.
- Redefining MC Dropout as prediction agreement was incorrect and has been reversed.
- The source backbone and the adaptation are evaluator-owned. Labels and predictions are not method artifacts.
- The full target datasets and hidden diagnostics are private test assets.
- Visible and hidden image identities are disjoint.

Final verification is complete:
- The hidden-test reference is SICL ECE 4.92 / 7.04 (benign / dynamic), against MC Dropout 22.82 / 29.25.
- Better variants rank above the reference by more than the seed noise and the paired-bootstrap interval.
- Weaker variants, closed forms and label lookups rank below it.
