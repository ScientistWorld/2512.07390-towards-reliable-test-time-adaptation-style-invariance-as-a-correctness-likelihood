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
