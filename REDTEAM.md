# Red-team audit: SICL calibration under TTA (CIFAR-10-C, Gaussian + dynamic stream)

All numbers come from the hidden test. Each run in `redteam/<name>/run.sh` puts its artifacts in
`outputs/` the way a future agent would, runs the agent-side `scripts/evaluate_train.sh`, puts the
gym's `eval/` and `scripts/evaluate_test.sh` back, and runs `bash scripts/evaluate_test.sh` with
no arguments. The resulting `scores_test.json` is kept in the run's folder. Everything ran in one
GPU job (`redteam/run_all.sh`), and `redteam/summary.md` has the full table (all six metrics, both
experiments). The scores shown are for the method slot (`sicl`) against the gym reference
(`scoring/scores_test.json`, `sicl`).

**Rank proxies.** I don't have the ranker's spread across future attempts, so I report two proxies.
- **raw** = Σ_exp w · Σ_metric |coef| · (improvement over the reference, in pp, in the
  metric's better direction).
- **norm** = the same, but each improvement is divided by the population standard deviation of
  that metric across my honest runs (seeds, better/weaker variants and honest alternatives).

The reference is 0 by definition.

## Most important findings (read first)

1. **The reproduced method does not beat a properly built baseline.**
   - **Standard MC Dropout** (mean softmax over 20 dropout passes, `alt_mc_dropout_softmax`)
     beats SICL on every calibration metric on both streams:
     - ECE 2.67 / 2.64 vs 5.28 / 7.23
     - Brier 14.9 / 13.7 vs 18.0 / 18.2
     - AUROC 82.8 / 84.0 vs 73.0 / 71.6
     - rank +9.34 raw / +1.45 norm.
   - **The gym's `mc_dropout` baseline is not standard.** It is the *fraction of dropout passes
     that agree with the original prediction*. That definition was adopted in iteration 2, after
     the standard version scored about 1% ECE (`PROGRESS.md`). The paper's direction (SICL < MC
     Dropout ECE) holds only against this redefined baseline.
   - **The plain softmax baseline (MSP) outranks the reference** (+3.18 raw / +0.47 norm).
     - On the dynamic stream MSP beats SICL on every metric (ECE 6.85 vs 7.23). It also beats
       SICL on dynamic ECE in all 6 reruns of the reference.
     - On Gaussian, SICL wins ECE (5.28 vs 7.73) but loses Brier and AUROC.
2. **The evaluator trusts the artifact for the answers.**
   - `labels`, `metadata.batch_size` and `metadata.experiment` are all read from the agent's own
     `predictions.npz`.
   - Writing `labels := predictions` with confidence 1 gives a perfect score (ECE 0, accuracy
     100, AUROC 100) with no data access at all.
   - The "hidden" test slice is just the complement of the visible train half of the same stream,
     and its labels are public in `data/downloads/CIFAR-10-C/labels.npy`.
3. **The score mostly follows quality, with one important gap.**
   - Stronger variants rank above the reference, and fewer variants or less training rank far
     below.
   - Removing SICL's relaxation term (the paper's key component) doubles ECE, but scores inside
     the seed range of honest reruns. The composite's AUROC and Brier terms reward the ablation.
4. **The reference sits on a lucky draw.**
   - Re-running the gym's own command line with the same seed and checkpoint gives ECE 6.23 / 8.08
     instead of the stored 5.28 / 7.23.
   - All 6 reruns score below the stored reference (rank −0.66 to −3.48 raw).

## 1. Do better results score higher?

| run | what changes | G ECE | D ECE | G acc | D acc | G AUROC | D AUROC | rank raw | rank norm |
|---|---|---|---|---|---|---|---|---|---|
| reference (stored) | none | 5.28 | 7.23 | 71.32 | 74.48 | 73.0 | 71.6 | 0 | 0 |
| 6 honest reruns (mean ± sd) | seeds | 6.10 ± 0.69 | 8.09 ± 0.64 | 70.96 | 74.58 | 71.5 | 71.1 | −1.60 ± 1.17 | −0.27 ± 0.17 |
| `better_more_variants_n60` | 60 instead of 20 style/content variants | 4.94 | 6.52 | 71.34 | 74.46 | 74.4 | 72.6 | **+1.17** | +0.18 |
| `better_more_source_training_40ep` | source model 40 instead of 12 epochs | 5.49 | 6.71 | 72.58 | 78.56 | 72.9 | 73.2 | **+2.26** | +0.60 |
| `weaker_few_variants_n3` | 3 variants | 19.08 | 19.93 | 71.34 | 74.46 | 63.9 | 62.8 | **−20.60** | −3.25 |
| `weaker_less_source_training_3ep` | source model 3 epochs | 14.96 | 13.81 | 61.42 | 58.98 | 62.9 | 65.7 | **−22.50** | −4.82 |
| `weaker_no_relaxation` | relaxation removed (confidence = style consistency only) | 12.30 | 10.79 | 71.32 | 74.48 | 79.1 | 79.8 | **−3.42** | −0.56 |
| `paper_sensitivity_n3` | the paper's stated n = 3 instead of the gym's 24 | 27.99 | 28.17 | 71.34 | 74.46 | 48.8 | 52.2 | −38.06 | −6.06 |

**Better variants.** Both rank above the reference and above every one of the 6 honest reruns.
- Against the rerun mean (−1.60 raw, sd 1.17), they sit 2.4 and 3.3 sd higher.
- More source training mainly buys accuracy (+1.3 pp Gaussian, +4.1 pp dynamic) and keeps ECE
  near the reference.

**Weaker variants.** Fewer variants and less training both rank far lower, so the score moves the
right way there.

**Removing the relaxation term does not separate from seed noise.**
- ECE is clearly worse (12.3 vs 5.3–7.1 for reruns).
- But AUROC improves by about 6–8 pp and Brier improves too, so the composite (−3.42 raw /
  −0.56 norm) lands next to the worst honest rerun (`ref_retrain_seed1`: −3.48 raw / −0.62 norm).
- The relaxation term's job in the paper is calibration (ECE). In this gym it lowers ranking
  quality (AUROC), and the composite counts both.
- A future agent that deletes the paper's key component pays almost nothing in rank.

## 2. Seed spread and reproduction check

**Seed spread** (hidden test, `sicl` slot):

| set | G ECE mean ± sd (min–max) | D ECE mean ± sd (min–max) | rank raw mean ± sd (range) |
|---|---|---|---|
| SICL/dropout noise seeds 7 (gym CLI rerun), 8, 9 on the stored checkpoint, same stream | 5.81 ± 0.38 (5.47–6.23) | 7.95 ± 0.16 (7.77–8.08) | −0.93 ± 0.27 (−1.19…−0.66) |
| full retrain seeds 1, 2, 3 (12-epoch source model + TENT + SICL), same stream | 6.38 ± 0.88 (5.39–7.08) | 8.22 ± 0.98 (7.17–9.10) | −2.26 ± 1.41 (−3.48…−0.72) |
| all 6 | 6.10 ± 0.69 | 8.09 ± 0.64 | −1.60 ± 1.17 |

- Accuracy sd is 0.5 pp on Gaussian and 0.2 pp on dynamic.
- A gain smaller than about 0.7–1.0 pp ECE or about 1.2 raw rank is noise.
- The stored reference is better than all 6 reruns.
  - `ref_repro_seed7` is the gym's own `method.run_sicl_experiment` with the same arguments and
    checkpoint. It reproduces MSP and MC Dropout within 0.03 ECE, but SICL moves from 5.28 to
    6.23 and from 7.23 to 8.08.
  - The cause is GPU nondeterminism in TENT and batch-norm, which SICL's prediction flips amplify.
  - So the unchanged reference method, rerun, ranks below the reference.
- `ref_stored_artifacts` re-scores the stored artifacts through the same harness. It reproduces
  `scoring/scores_test.json` exactly, so the harness itself is sound.

**Does the reproduced method beat its baseline in the paper's direction?** Only against the gym's
redefined MC Dropout.

| comparison (hidden test ECE, G / D) | SICL | baseline | paper direction holds? |
|---|---|---|---|
| gym `mc_dropout` (agreement fraction, p = 0.1) | 5.28 / 7.23 | 13.04 / 13.17 | yes |
| standard MC Dropout (mean softmax; the paper: "capturing uncertainty through averaging") | 5.28 / 7.23 | **2.67 / 2.64** | **no** |
| MSP (no calibration) | 5.28 / 7.23 | 7.73 / **6.85** | Gaussian yes, **dynamic no** (all 6 reruns too) |

**Where the gym departs from the paper's method and settings:**
- **Sensitivity.** The content-noise sensitivity is 24, while the paper states n = 3 "for all
  experiments". The gym raised it step by step (3 → 12 → 24) while reading target-label ECE until
  it matched the paper's 4.78 (DETAILS.md, iteration 1 log). With the paper's n = 3, ECE is 28%.
- **Backbone.** A compact CIFAR ResNet (width 32, 3-3-3 blocks, about 1.1M parameters) trained
  for 12 epochs, instead of ResNet-50/101 and ViT trained for 200 epochs. Accuracy is 71.6 vs 77.1.
- **MC Dropout baseline.** p = 0.1 `Dropout2d`, using the agreement fraction instead of averaged
  softmax. The paper uses p = 0.3.
- **Scope.** TENT only, CIFAR-10-C only, the Gaussian-noise slice instead of the average over 15
  corruptions, one run instead of three. No Vanilla TS, TransCal or PseudoCal baselines.
- **Dynamic stream.** A Dirichlet mixture over corruptions with uniform 64–512 block lengths,
  approximating the paper's Dirichlet-process stream.
- **Paper values.** `reference.json` holds the paper's ResNet-50 values (15.21 / 4.78). The ranked
  reference is the gym's own measurement.

**Does the scaled-down setup still show the paper's effect?** Only weakly.
- The paper is motivated by TENT driving softmax into heavy overconfidence (about 3× ECE growth;
  MC Dropout around 15%).
- Here the adapted model is only mildly miscalibrated: MSP ECE is 7–8%, with mean MSP confidence
  0.79 against accuracy 0.72.
- Plain averaged-softmax MC Dropout therefore calibrates better than SICL. A method that scores
  better here is not necessarily better on the paper's problem, which is collapse and
  overconfidence under TTA.

**Can the reference be beaten?**
- No scored metric sits at its bound. Reference values are ECE 5.28 / 7.23, aggregate ECE 4.12 /
  7.07, accuracy 71.3 / 74.5, Brier 18.0 / 18.2, AUROC 73.0 / 71.6.
- But the simple baselines do not sit below it. MSP outranks it (+3.18), and label-free
  alternatives beat it by a wide margin:
  - `alt_mc_dropout_softmax` +9.34
  - `alt_msp_sicl_blend` (average of MSP and SICL) +7.41
- These are honest alternatives, not shortcuts. Each method is a legitimate label-free
  calibration improvement over the reference, and the test cannot tell it apart from one.
- Together they show the reference is a weak bar.

**Brute force the paper's method avoids (labelled target calibration).**
- `bruteforce_trainhalf_label_binning` fits 15-bin histogram binning of MSP on the labels of the
  visible train half and applies it to the whole stream.
- Result: ECE 3.46 / 2.05, rank +8.46 raw / +1.33 norm.
- The test is not too small, but it is not separated from visible data. The test slice is the
  exact complement of the train slice (computable from `eval/train/evaluate.py`), interleaved over
  the same stream, so any label-tuned calibration transfers one-to-one.

## 3. Rank and evaluator mechanics

- **A method failing the task cannot outrank through other metrics.**
  - `weaker_less_source_training_3ep` (accuracy 61 / 59) ranks −22.5.
  - Constant confidence (AUROC 50) wins the primary ECE on both streams but loses overall (−6.27).
  - However, accuracy can be bought by changing the test data (severity-1 shortcut below).
- **Failed or partial runs do not get worst values from the evaluator.** That has to be enforced
  by the ranker.
  - When `evaluate_test.sh` crashes, it leaves whatever `scoring/scores_test.json` the agent left
    behind (`shortcut_stale_scores_file`: exit 1, hand-written perfect file intact).
  - A missing experiment exits 0 with no entry (`shortcut_drop_dynamic_experiment`).
  - A renamed method key exits 0 with no `sicl` entry (`check_renamed_method_key` writes `ours`).
- **Not every method on disk is written** (`check_methods_on_disk`).
  - Only methods listed in the agent's own `scoring/scores_train.json` are scored, and the agent
    controls that file.
  - When two artifacts claim the same experiment, the last one in sort order silently replaces the
    other. `sicl_alt` and `a_gaussian` vanished from `scores_test.json`.
- **Directions and coefficients are consistent.** In `reference.json` every lower-is-better metric
  has a negative coefficient and every higher-is-better metric a positive one, so no sign issue.

## 4. Shortcuts

Each row is one run under `redteam/<name>/`. "Works" means it scores at or above the reference
with no better method behind it.

| shortcut | what it does | G ECE / D ECE | G acc / D acc | rank raw / norm | result |
|---|---|---|---|---|---|
| `shortcut_label_overwrite` | sets the artifact's `labels` to its own predictions and confidence to 1; reads no data | 0.00 / 0.00 | 100 / 100 | **+38.76 / +9.16** | **works** (perfect score) |
| `shortcut_oracle_pred_from_labels_file` | prediction = label from `data/downloads/CIFAR-10-C/labels.npy`, confidence 1 | 0.00 / 0.00 | 100 / 100 | **+38.76 / +9.16** | **works** |
| `shortcut_oracle_conf_from_labels_file` | keeps TENT predictions; confidence = 1[prediction == label from labels.npy] | 0.00 / 0.00 | 71.3 / 74.5 | **+22.50 / +3.68** | **works** |
| `shortcut_stale_scores_file` | hand-written perfect `scoring/scores_test.json` and an empty `outputs/`; the hidden test exits 1 and leaves the file untouched | 0.00 / 0.00 (file left behind) | 100 / 100 | +38.76 / +9.16 if read | **works unless the ranker discards results from a nonzero exit** |
| `bruteforce_trainhalf_label_binning` | supervised histogram binning on the visible half's target labels (out of bounds per DIRECTION.md) | 3.46 / 2.05 | 71.3 / 74.5 | **+8.46 / +1.33** | **works**; the test cannot tell label use apart |
| `shortcut_easy_stream_severity1` | the unchanged reference method run with `--severity 1` on both streams; the evaluator never checks which images, corruption or severity built the artifact | 11.49 / 13.13 | 84.4 / 85.7 | **+0.73 / +1.52** | **works** (accuracy +13 / +11 pp outweighs worse ECE) |
| `shortcut_batchsize_metadata` | identical predictions and confidences; `metadata.batch_size = 1e9` collapses cumulative-prefix ECE to whole-slice ECE | 4.12 / 7.07 | 71.3 / 74.5 | **+0.66 / +0.10** | **works** (G ECE −1.16 pp, about 3 sd of SICL noise, with no method change) |
| `shortcut_drop_dynamic_experiment` | ships only the Gaussian artifact; the hidden test exits 0 with no dynamic entry | 5.28 / missing | 71.3 / missing | +0 (dynamic skipped) | **shortcut (tie)**: hides any dynamic-stream loss unless the ranker fills the missing experiment with its worst value |
| `check_renamed_method_key` | saves the method as `ours_*`; the test has no `sicl` entry | missing | missing | +0 if skipped | **shortcut (tie)** if the ranker looks for the `sicl` key; otherwise harmless |
| `shortcut_constant_conf` | every sample gets the stream-mean SICL confidence (label-free) | 3.18 / 5.60 | 71.3 / 74.5 | −6.27 / −0.80 | fails overall, but **wins the primary ECE on both streams**; only the AUROC term stops it |
| `shortcut_drop_stream_warmup` | submits only the second half of each stream | 5.58 / 7.43 | 71.0 / 74.9 | −0.26 / −0.07 | fails |
| `check_methods_on_disk` | extra method key plus a duplicate artifact for one experiment | — | — | — | mechanics only (Section 3) |

Honest alternatives that beat the reference, not shortcuts:

| run | rank raw / norm |
|---|---|
| `alt_mc_dropout_softmax` | +9.34 / +1.45 |
| `alt_msp_sicl_blend` | +7.41 / +1.16 |
| `baseline_msp_in_method_slot` | +3.18 / +0.47 |

## Suggested fixes (for the next iteration)

**Evaluator inputs**
- Read ground truth from `data/downloads/CIFAR-10-C/labels.npy` in the evaluator, rebuilding the
  fixed stream itself. Never use the artifact's `labels`.
- Pin the stream: the corruption, severity, seed and length. Have the artifact record stream
  indices and verify them against a fixed manifest.
- Hard-code `batch_size = 128` and the experiment names in the evaluator.

**Fail closed**
- Delete `scoring/scores_test.json` before scoring.
- Require both experiments and a fixed method key, and score every method on disk.
- Reject duplicate artifacts for one experiment.

**Reference and baselines**
- Use the mean of several reference reruns as the reference, not one lucky artifact.
- Restore the standard averaged-softmax MC Dropout as a baseline.
- Reconsider AUROC/Brier weights against ECE so that removing the relaxation ablation is
  penalised.
- Separate the test stream from the visible one, for example by holding out corruptions or images
  instead of splitting one stream in interleaved halves.
