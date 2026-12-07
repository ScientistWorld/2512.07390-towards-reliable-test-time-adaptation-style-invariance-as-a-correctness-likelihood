- **Paper ID:** 2512.07390
- **Title:** Towards Reliable Test-Time Adaptation: Style Invariance as a Correctness Likelihood
- **Domain:** Computer Vision / Calibration / Test-Time Adaptation
- **TL;DR:** The paper calibrates online-adapted classifiers by estimating whether predictions are invariant to feature-level style changes.

## Short Summary

The paper studies uncertainty calibration under test-time adaptation, where both the test distribution and the model can change during deployment. It argues that conventional static calibration and dropout-style ensembles are poorly matched to this setting. SICL estimates correctness likelihood from prediction consistency across content-preserving style variants and applies a relaxation term for collapse cases. The reported experiments show large ECE reductions across CIFAR-10-C, CIFAR-100-C, and ImageNet-C with several adaptation methods.

## Key Results

- Average ECE reduction of about 13 percentage points over calibration baselines across the full benchmark grid.
- On CIFAR-10-C Gaussian noise with TENT, MC Dropout reports 15.21% ECE while SICL reports 4.78% ECE.
- The method requires no target labels, source data, or calibration training.

## This Benchmark

- Scale: a CIFAR ResNet-18 source model (the paper's lightweight backbone) on CIFAR-10-C at severity 5.
- Adaptation: TENT at lr 5e-3, the regime in which this backbone shows the overconfidence growth the paper reports.
- Streams: benign and dynamic. The hidden test uses 8 corruption types never seen on the visible slice.
- Ranked method: registered as `outputs/sicl/`. See `briefing/evaluation.md` for the interface.


The final data split, scoring rules, checks and limitations are recorded in [HARDENING.md](HARDENING.md).

---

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


## Setup (fixed by the evaluator)

- **Source classifier:** a CIFAR ResNet-18 trained on clean CIFAR-10 (images 0-44,999 of the training set, 200 epochs), shipped as `data/backbone/resnet18_c10.pt`. The API for reading its features is documented in `data/backbone.py`.
- **Online adaptation:** TENT, i.e. entropy minimisation of the BatchNorm affine parameters with test-batch statistics, using Adam at lr 5e-3, batches of 128, and one update per arriving batch. The model is reset to the source weights at the start of every stream. After each update, the adapted model predicts the batch (argmax). Every method sees the same images, the same adaptation trajectory and the same predictions, so accuracy is identical across methods and is reported, not scored.
- **Target data:** CIFAR-10-C, severity 5, 10,000 arrivals per stream. Visible streams use image identities 0–4,999; hidden streams use the disjoint other 5,000. Each benign stream has two independent permutations of its own pool. Dynamic streams sample without replacement within each corruption until that pool is exhausted.
  - *Benign streams:* one corruption type, in i.i.d. order.
  - *Dynamic streams:* corruption types arrive in temporally correlated blocks, drawn from a Dirichlet mixture over types with block lengths of 64-512 images.
- **Visible slice** (`eval/train/`): 7 benign streams (Gaussian noise, defocus blur, glass blur, snow, brightness, elastic transform, JPEG) and 2 dynamic streams over those 7 types.
- **Hidden test** (`eval/test/`), with full archives, answers, recipes and diagnostic raw outputs confined there: the other 8 corruption types (one benign stream each, in hidden orders) and 3 hidden dynamic streams over those 8 types. The test never retrains anything. It runs each registered estimator on these streams and scores what it returns.

## Interface

A method is a confidence estimator registered as `outputs/<name>/estimator.json`:

```json
{"entry": "package.module:FactoryOrClass", "kwargs": {"...": "..."}}
```

For every stream the evaluator calls `FactoryOrClass(**kwargs)` once, so state can be kept within a stream. For every online batch it then calls `estimator(model, images, pred)` with:

- a private copy of the adapted model (eval mode; BatchNorm uses batch statistics);
- the normalized batch (`N×3×32×32` tensor);
- the model's predicted classes.

The call must return `N` confidences in [0, 1], one per prediction. The ranked method slot is `outputs/sicl/`. Every other method directory on disk is scored too and reported alongside. A directory without a valid registry is a failed submission. Names beginning with `_` or `.` are reserved for diagnostics; baseline names are evaluator-owned.

While it runs, an estimator is confined:
- it cannot read the dataset files (`data/downloads/`, `shared/`), the evaluator (`eval/`) or the visible slice's saved labels (`outputs/_train_raw/`);
- it cannot write to `data/`, `eval/`, `scoring/` or `scripts/`;
- it cannot spawn processes or signal the evaluator.

Labels are attached only after an estimator's worker has returned.

## Metrics (per stream, then averaged over the streams of an experiment)

- `ece_percent` (lower is better; coefficient 1.0): cumulative online expected calibration error. Use 15 equal-width confidence bins, compute ECE on each cumulative prefix of the stream (one prefix per arriving batch of 128), then average over prefixes.
- `brier_score_percent` (lower is better; coefficient 0.3): mean squared difference between confidence and correctness, ×100.
- `correctness_auroc_percent` (higher is better; coefficient 1.0): AUROC of the confidence for separating correct from incorrect predictions.

The two experiments (`cifar10c_benign_tent` and `cifar10c_dynamic_tent`) have weight 0.5 each. A method that is missing, crashes, never returns, returns a non-finite value or one outside [0, 1], or whose run diverges from the evaluator's predictions gets the worst value of every metric in every experiment: ECE 100, Brier 100, AUROC 0.

For ranking, each metric’s improvement is oriented by `higher_is_better`, multiplied by the magnitude of its coefficient and the experiment weight, and divided by the population standard deviation of that metric across the attempts being ranked. A zero-spread metric contributes zero. The diagnostic ranks in hardening reports use their stated cohort; future ranks depend on the future cohort. Runtime is never scored or used as a cutoff.

## Baselines (computed by the evaluator on the same adapted model)

- `msp`: softmax probability of the predicted class.
- `mc_dropout`: averaged softmax over 20 stochastic passes through the classifier's dropout layer (p = 0.3).
- `vanilla_ts`: softmax at a single temperature, fitted by NLL on held-out clean CIFAR-10 images (45,000-49,999).

## Running

- `bash scripts/evaluate.sh` scores every registered estimator plus the baselines on the visible slice and writes `scoring/scores.json`.
- `bash scripts/evaluate_train.sh` does the same and writes `scoring/scores_train.json`.
- Per-sample confidences, predictions and labels of the visible streams are saved to `outputs/_train_raw/<name>.npz`.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It writes `scoring/scores_test.json`.
