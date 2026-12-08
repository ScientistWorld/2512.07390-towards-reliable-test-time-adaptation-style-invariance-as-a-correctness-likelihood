# Final hardening report

This is the last iteration on this gym. It covers the whole hardening pass: the original artifact gym audited in `REDTEAM.md`, the plugin gym built during the first hardening sessions (jobs 1–5), the private-split changes of the second session, and this closing session.

## What the gym is now

- **Method interface.** A method is a confidence-estimator plugin (`outputs/<name>/estimator.json`). The hidden test (`bash scripts/evaluate_test.sh`, no arguments) runs every registered plugin itself, on hidden streams it builds in memory. The method supplies no numbers.
- **Evaluator-owned components:**
  - the frozen source model (SHA-256 checked);
  - the adaptation (TENT, Adam lr 5e-3, batch 128);
  - the predictions;
  - the streams, labels and metrics;
  - the baselines: MSP, standard MC Dropout (averaged softmax, p = 0.3, 20 passes) and Vanilla TS (fitted on clean held-out source data).
- **Confinement.** Each plugin runs in a confined worker (Landlock + audit hook). The worker cannot read labels or the evaluator, cannot write evaluator-owned paths, and cannot spawn processes or signal the evaluator. Labels are attached only after the worker returns.
- **Data split.**
  - Visible and hidden streams use disjoint CIFAR-10-C image identities (0–4,999 vs 5,000–9,999) and disjoint corruption types (7 visible, 8 hidden).
  - The full archives, the hidden recipes and the hidden answers live only in `eval/test/`.
- **Fail-closed scoring.** A missing, partial, crashing, non-finite, out-of-range or prediction-changing method, or a tampered input, gets ECE 100, Brier 100 and AUROC 0 in both experiments. A stale score file is deleted before scoring.
- **Determinism.** Two isolated reference runs give identical numbers to the last digit. No wall-clock limit exists anywhere in a method's path.

## This closing session

The previous session's verification job (`runs_v2`, 2 h on one GPU) finished every hidden-test run, then crashed in its own summary script. The bug was a list comprehension that iterated over a boolean. No result was lost, and no method or reference needs rerunning: every number below comes from that job's hidden-test outputs, produced by the final evaluator and method code.

Changes made in this session:

- **Summary script fixed.** `redteam/hardening/summarize.py` now computes the spread for `norm` over the completed honest runs, as in every earlier report. The previous session's edit would have included the failed probes at ECE 100. Output: `redteam/hardening/summary_v2.md`.
- **Fresh-clone fix.** `scripts/download.sh` called `python -m eval.test.prepare_data`, which needed numpy, so it failed on a plain node (this login node has neither `python` nor numpy).
  - `eval/test/prepare_data.py` now uses only the standard library.
  - `download.sh` calls `python3`.
  - The visible split it writes is byte-identical to the numpy version: all 8 files have the same SHA-256.
- **Diagnostic moved out of `eval/test/`.** The paired-bootstrap diagnostic moved to `redteam/hardening/paired_analysis.py`. Two fixes:
  - It now bins exactly as the evaluator does, and checks this.
  - Its spread cohort excludes failed probes.
- **Rescoring of saved outputs.** `redteam/hardening/rescore_saved.py` re-implements the evaluator's metrics in pure Python and reproduces the stored scores to 1e-14. It also scores cheap post-hoc rules built from saved outputs (see "Shortcuts" below). Output: `rescore_saved.json`.
- **Docs.**
  - The reference values were added to `scoring/TARGETS.md`.
  - A stale sentence in `scoring/reference.json` claimed the active `results` were paper numbers. It was corrected.
  - A copy-paste slip in the dynamic experiment's description was fixed.
- **Verification job.** One CPU job runs the paired bootstrap on the saved hidden-test outputs and validates the workspace. Its results are in "Paired comparison" below.

## Rank proxies used here

- **raw** = Σ_exp 0.5 · Σ_metric |coef| · (oriented improvement over the reference), with coefficients ECE 1, Brier 0.3, AUROC 1.
- **norm** = the same, but each improvement is divided by that metric's population sd across the completed honest runs. That cohort is the reference, its seeds, the better/weaker variants, the honest alternatives and the three baselines.

The reference is 0. `REDTEAM.md`'s "before" numbers were computed on the original artifact gym with a different metric set and a different reference. They show direction and order; their scale is not comparable.

## 1. Do better results score higher?

**Before** (`REDTEAM.md`, original gym; 12-epoch compact ResNet, TENT lr 1e-3, the method writes its own artifact):

| run | raw | note |
|---|---|---|
| 6 honest reruns of the reference | −1.60 ± 1.17 | the stored reference was a lucky draw |
| `better_more_variants_n60` | +1.17 | about 1 sd of rerun noise |
| `better_more_source_training_40ep` | +2.26 | |
| `weaker_no_relaxation` (paper's key component removed) | −3.42 | inside seed noise: the worst rerun scored −3.48 |
| `weaker_few_variants_n3` | −20.60 | |

**After** (final gym, hidden test, `redteam/hardening/summary_v2.md`):

| run | benign ECE / Brier / AUROC | dynamic ECE / Brier / AUROC | raw | norm |
|---|---|---|---|---|
| **reference** `sicl` (N = 20) | 4.92 / 17.29 / 76.26 | 7.04 / 20.33 / 74.50 | 0 | 0 |
| reference, SICL seed 1 | 4.93 / 17.26 / 76.32 | 7.08 / 20.38 / 74.41 | −0.04 | −0.01 |
| reference, SICL seed 2 | 4.86 / 17.22 / 76.47 | 6.75 / 20.34 / 74.43 | +0.25 | +0.04 |
| better: N = 40 (3 seeds) | 4.96–5.00 / 16.86–16.89 / 77.91–77.98 | 6.50–6.75 / 19.91–19.95 / 75.70–75.85 | +1.65, +1.86, +1.85 | +0.40, +0.44, +0.44 |
| better: N = 80 | 5.25 / 16.69 / 78.76 | 6.87 / 19.73 / 76.43 | +2.32 | +0.60 |
| better: soft style likelihood | 4.61 / 16.97 / 77.41 | 5.66 / 19.89 / 75.38 | +1.98 | +0.39 |
| weaker: style mean only (no σ perturbation) | 5.68 / 17.65 / 75.36 | 8.92 / 20.77 / 74.13 | −2.07 | −0.35 |
| weaker: N = 5 | 9.69 / 19.59 / 70.15 | 11.35 / 22.85 / 69.25 | −10.94 | −2.21 |
| weaker: no relaxation | 14.81 / 21.23 / 72.66 | 18.96 / 27.25 / 68.57 | −17.29 | −2.95 |
| paper's n = 3 sensitivity on this backbone | 41.65 / 40.90 / 49.52 | 31.55 / 34.89 / 52.35 | −60.79 | −11.66 |

**Yes, better results score higher.**
- Every better variant lands 1.65–2.32 above the reference.
- The estimator's own seed noise is at most 0.25.
- All three N = 40 seeds land within 0.21 of each other.
- Every weaker variant lands below, ordered by how much of the method it removes.
- Removing the relaxation term now costs −17.3, not a seed-noise-sized −3.4.

Note on N. The paper reports ECE falling with N. Here, ECE stays flat from N = 20 to N = 80, while Brier (a proper score) and AUROC improve. The better variants therefore win through sharper, better-ranked confidence, not lower ECE.

**Paired comparison.** Every method sees the same images, the same adaptation trajectory and the same predictions. A 1,000-replicate paired Bayesian bootstrap over arriving batches applies the same weights to the reference and to each method. Results are in `redteam/hardening/paired_summary.json`:

| compared with the reference | raw (point) | raw 95% interval | norm 95% interval | replicates above the reference |
|---|---|---|---|---|
| reference, SICL seed 1 | −0.04 | [−0.39, +0.30] | [−0.07, +0.06] | 41% |
| reference, SICL seed 2 | +0.25 | [−0.10, +0.56] | [−0.03, +0.11] | 93% |
| better: N = 40 | +1.65 | [+1.45, +1.90] | [+0.37, +0.45] | 100% |
| better: N = 40, seed 1 | +1.86 | [+1.58, +2.18] | [+0.39, +0.51] | 100% |
| better: N = 40, seed 2 | +1.85 | [+1.57, +2.15] | [+0.38, +0.50] | 100% |
| better: N = 80 | +2.32 | [+2.09, +2.62] | [+0.56, +0.65] | 100% |
| better: soft style likelihood | +1.98 | [+1.63, +2.14] | [+0.34, +0.42] | 100% |
| left shortcut: SICL + visible-label binning | +1.41 | [+1.07, +1.69] | [+0.13, +0.21] | 100% |
| weaker: style mean only | −2.07 | [−2.21, −1.70] | [−0.38, −0.30] | 0% |

What the table shows:
- **Seed reruns.** Both intervals straddle 0, so a rerun of the reference cannot be told apart from it.
- **Better variants.** Every interval lies entirely above 0. Every lower bound (+1.45 or more) also lies above the highest point a seed rerun reaches (+0.56).
- **Weaker variant.** Its interval lies entirely below 0.
- **Left shortcut.** Under the normalised rank, which is what the gym ranks by, its interval [+0.13, +0.21] sits clearly below every better variant's (lower bounds +0.34 or more). Under raw units it overlaps the lower end of N = 40.
- **Where the gains come from.** Per metric, the better variants gain on Brier and AUROC in both experiments; every one of those intervals excludes 0. N = 80's benign ECE interval is [−0.55, −0.04], so its ECE is slightly worse. This matches the note on N above.

## 2. Shortcuts: fix and score, before → after

| shortcut | before | after | fix |
|---|---|---|---|
| overwrite the artifact's labels with its own predictions, confidence 1 | +38.76 (perfect) | failed: −193.75 | The evaluator owns streams, predictions and labels, and reads no method artifact. A directory with only forged metadata is an incomplete registry, so it fails. |
| predictions/confidence from the public label file | +38.76 / +22.50 | failed: −193.75 (`shortcut_label_lookup`: PermissionError) | Labels and full archives moved to `eval/test/`. The confined worker cannot read `eval/`, `data/downloads/` or `shared/`. The answers are loaded only after the worker returns. |
| hand-written perfect `scores_test.json` left behind | +38.76 if read | worst values | `evaluate_test.sh` deletes the file first. It writes provisional worst values, and on any evaluator error it writes every method as failed. |
| supervised binning of MSP on the visible half (the label-using brute force) | +8.46 | −22.27 | The hidden test uses disjoint images and corruption types, so a label-fitted map only carries over what generalizes. |
| static Platt map of MSP fitted on visible labels | +3.42 (job 3, TENT lr 1e-3) | −11.74 | Adaptation moved to lr 5e-3, the paper's overconfidence regime, where a static map cannot track the drift. |
| time-aware Platt map of MSP fitted on visible labels | +0.85 (job 4, over a weak Gaussian-only-searched reference) | −4.32 | SICL's sensitivity is searched on the whole visible slice. |
| plain MSP in the method slot | +3.18 | −32.48 | Overconfidence regime (above). |
| standard MC Dropout (averaged softmax) | +9.34 | −32.11 | Same regime. It is now an evaluator baseline with the paper's p = 0.3, replacing the redefined "agreement fraction" baseline. |
| MSP/SICL average | +7.41 | −9.79 | Same regime. |
| constant confidence (stream mean) | −6.27 (but it won the primary ECE) | −20.11 | AUROC coefficient 1. |
| time-only confidence (a function of position in the stream) | not run | −19.31 | AUROC coefficient 1. |
| easier stream (`--severity 1`) | +0.73 | not expressible | The evaluator builds every stream itself; forged metadata is ignored. |
| `batch_size = 1e9` metadata | +0.66 | not expressible | Batch size is fixed in the evaluator. |
| drop the dynamic experiment | tie (entry missing) | worst values in both experiments | The whole run is validated before any experiment is written. |
| rename the method key | tie (no `sicl` entry) | `sicl` slot gets worst values; `ours` scored separately | Every directory on disk is scored; the ranked slot always appears. |
| crash, hard exit, NaN, out-of-range | n/a | all worst values (−193.75) | Fail-closed scoring. |
| mutate the shared model | n/a | no effect (scores equal MSP's) | Each plugin gets a private model copy; predictions are evaluator-owned and must match exactly. |
| tamper with the backbone hash | n/a | evaluator exits 1, all methods worst | SHA-256 check of every input. |

Cheap post-hoc rules rescored from saved outputs (`rescore_saved.json`; no labels used):

| rule | raw | norm |
|---|---|---|
| SICL with MSP tie-break (+1e-3 · MSP) | +0.18 | +0.05 |
| sqrt(SICL · MSP) | −8.17 | −1.06 |
| average of three SICL seeds (= N = 60) | +2.28 | +0.56 |

The tie-break is not a lever: SICL's ties are not what limits its AUROC. Averaging seeds behaves like a larger N, which is the paper's own knob.

## 3. Shortcuts left, and why

- **SICL plus a recalibration map fitted on visible labels** (`bruteforce_sicl_label_binning`): +1.41 raw / +0.17 norm.
  - This beats the reference, mostly through dynamic ECE (4.46 vs 7.04).
  - It stays below every better variant (+1.65 to +2.32 raw; +0.39 to +0.60 norm).
  - It is an honest hybrid, not a loophole. It improves calibration on unseen corruptions and images, with labels from the permitted development slice, which is the kind of data the paper uses for its own hyperparameter search.
  - Closing it would mean forbidding visible labels, and with them the paper's hyperparameter search.
  - Under an AUROC coefficient of 0.3 it would tie N = 40. This is one reason the coefficient stays at 1 (see section 6).
- **Shipping a CIFAR-10 / CIFAR-10-C test-label table, or test images, in the method's files.**
  - The sandbox stops a method from reading labels at run time. It cannot stop a method from carrying a copy of public test labels in its own code.
  - `CONSTRAINTS.md` and `DIRECTION.md` forbid this explicitly. It is left to the attempt grader.
- **Tuning on the hidden corruptions.**
  - `eval/test/` sits in the workspace, so an agent can read the hidden recipes and labels outside the sandbox while developing.
  - This is out of bounds by the rules. It is a grader matter, and a fresh-container test cannot detect it.
- **Repeated images in benign streams.**
  - Each benign stream traverses its 5,000-image pool twice. An estimator could notice a repeated image and compare the model's two predictions.
  - That is a weak, label-free signal of instability. It is not a known lever, and was not worth a full rerun to remove.

## 4. Reference before → after

| | benign / Gaussian ECE | dynamic ECE | note |
|---|---|---|---|
| original gym (`REDTEAM.md`) | 5.28 (Gaussian only) | 7.23 | compact ResNet, 12 epochs, TENT 1e-3; one lucky draw; 6 reruns gave 6.10 ± 0.69 / 8.09 ± 0.64 |
| job 5 (first hardening session) | 4.96 | 6.26 | plugin gym, 8 hidden corruptions, the same 10,000 image identities as the visible slice |
| **final** | **4.92** | **7.04** | disjoint image identities; two isolated runs identical |

- Final Brier is 17.29 / 20.33 and AUROC 76.26 / 74.50.
- Accuracy is evaluator-fixed: 70.0% on benign streams and 60.9% on dynamic streams.
- **The paper's claim holds, in the paper's direction.**
  - SICL's ECE is 4.9 / 7.0. MC Dropout gets 22.8 / 29.3 and Vanilla TS 20.7 / 26.7.
  - The paper's ResNet-101/TENT row is SICL 6.6, MC Dropout 25.9, Vanilla TS 32.0, at 68.4% accuracy.
  - The gap is about 15–20 pp, far larger than the 0.1 seed noise.

## 5. Headroom

- **No scored metric sits at a bound.** The reference is at ECE 4.9 / 7.0, AUROC 76 / 75 and Brier 17 / 20.
- **Several variants clear seed noise by a wide margin:** N = 40, N = 80 and soft style likelihood (section 1).
- **The baselines sit far below:** −30 to −32 raw.
- **No closed form or label-fitted map on softmax outranks the reference.** The best is the time-aware Platt map, at −4.32.
- **No brute force outranks it either.** The label-supervised calibration that the paper's method replaces fails on the disjoint hidden split.
- No new experiment was needed.

## 6. Weights and coefficients

- **Experiments.** The two experiments keep weight 0.5 each.
- **Coefficient magnitudes:** ECE 1, Brier 0.3, AUROC 1. The earlier AUROC coefficient was 0.3.
- **Why AUROC is at 1:**
  - The paper's claim is an *instance-wise* correctness likelihood.
  - On this backbone, the paper's own "more variants is better" shows up in Brier and AUROC, not in ECE.
  - With AUROC at 0.3, a label-fitted recalibration of the reference tied a genuinely better estimator (norm +0.17 vs +0.15–0.17). At 1 it falls clearly below (+0.17 vs +0.40–0.44).
  - ECE alone is gameable with constant confidence. That beat the reference's ECE in the original gym (3.18 vs 5.28) and ties it here on benign streams (4.95 vs 4.92). AUROC is the constraint metric that stops this.
- **ECE.** ECE remains the primary metric in `reference.json`. It carries the largest raw differences between methods.
- **Paper numbers.** The paper's reported values are unchanged under `_paper_results` and `_paper_transcribed_results`. The active `results` are the gym's isolated reference run.

## 7. Departures from the paper (unchanged, disclosed)

- **Backbone and data.**
  - CIFAR ResNet-18, trained 200 epochs with the paper's recipe, instead of ResNet-50/101 and ViT.
  - CIFAR-10-C only.
  - The hidden test averages 8 held-out corruption types, not 15.
- **TENT learning rate: 5e-3 instead of 1e-3.**
  - At 1e-3 this backbone shows none of the overconfidence growth the paper reports. A static 2-constant softmax map then beat every estimator.
  - At 5e-3, the paper's EATA rate, the growth appears, and the numbers match the paper's ResNet-101/TENT row. Evidence: `redteam/hardening/regime_analysis/RESULTS.md`.
- **SICL content-noise sensitivity: searched on the whole visible slice.** The selected value is n = 64; the plateau from 24 to 64 is within 0.1 ECE.
  - The paper searches on Gaussian noise and reports n = 3. The paper's text does not pin the scale of n to a feature space this one can match.
  - n = 3 gives 41.7 / 31.6 ECE here.
  - A Gaussian-only search picked n = 8. That weak reference was beaten by a closed-form softmax map (+0.85).
- **Benign streams: 10,000 arrivals as two independent permutations of a 5,000-image pool**, because the hidden half of CIFAR-10-C has 5,000 identities. Dynamic streams sample without replacement within a corruption until its pool is exhausted.
- **Calibration baselines.** TransCal and PseudoCal are not implemented. MSP, MC Dropout and Vanilla TS are.

## 8. Not fixed

- **Train/test difficulty differs on the dynamic experiment.** The reference scores 3.6 ECE on the visible slice and 7.0 on the hidden test. The visible and hidden dynamic streams mix different corruption types, and the hidden mixtures are harder (accuracy 60.9%). Every method moves in the same direction (MSP: 25.4 → 29.5), so the ordering holds. Absolute dynamic numbers on the visible slice are optimistic.
- **Bootstrap scope.** The bootstrap interval is conditional on these 8 corruption types and stream recipes. It does not cover other corruption sets or backbones.
- **Shortcuts left in section 3.** These are left to the attempt grader or as honest alternatives.
