# Why the fixed adaptation moved from TENT lr 1e-3 to lr 5e-3 (visible slice only)

Inputs: `redteam/hardening/regimes/*.npz` from job 3 (`redteam/hardening/regimes.py`):
per-sample predictions, labels, softmax confidence (MSP) and SICL confidence (the
registered reference, n = 24, N = 20) on the 7 visible benign streams and 2
visible dynamic streams, for four adaptation regimes, each stream from the
fixed ResNet-18. The scripts here are pure Python, so they run on the login
node: `pylib.py` holds the metric helpers (the gym's cumulative ECE, Brier and
AUROC), `analyze.py`, `strong.py`, `drift.py` and `long.py` print the tables below.

"Platt" = logistic regression of correctness on logit(confidence), fitted on the
labelled *other* visible benign streams (leave-one-corruption-out). For a
dynamic stream it is fitted on all 7 benign streams. This is the 2-constant
closed form that outranked the reference on the hidden test in job 3
(`bruteforce_msp_label_platt`: +3.42 raw).

## 1. Static recalibration of softmax vs SICL, by regime (mean over streams)

| regime | estimator | benign ECE | Brier | AUROC | dynamic ECE | Brier | AUROC |
|---|---|---|---|---|---|---|---|
| TENT lr 1e-3 (gym before) | MSP | 14.64 | 15.14 | 82.65 | 15.53 | 16.30 | 82.60 |
| | SICL | 5.90 | 12.80 | 78.09 | 6.00 | 13.84 | 77.98 |
| | Platt(MSP), fitted on same regime | **4.25** | **11.66** | **82.69** | **2.60** | **12.42** | **82.59** |
| BN statistics only | MSP | 13.46 | 15.37 | 84.28 | 13.61 | 15.28 | 84.80 |
| | SICL | 5.74 | 13.84 | 78.27 | 5.53 | 14.04 | 78.87 |
| | Platt(MSP), fitted on lr 1e-3 | 5.47 | 12.68 | 84.28 | 4.32 | 12.56 | 84.80 |
| TENT lr 5e-3 (gym now) | MSP | 24.74 | 31.10 | 66.85 | 27.45 | 34.16 | 64.71 |
| | SICL | **4.43** | **17.64** | **76.57** | **3.73** | **19.26** | **75.35** |
| | Platt(MSP), fitted on same regime | 9.93 | 20.46 | 67.08 | 7.65 | 21.80 | 64.37 |
| | Platt(MSP) + linear time term, same regime | 7.13 | 19.59 | 72.85 | 5.86 | 21.07 | 69.84 |
| | time-only confidence, same regime | 8.04 | 22.08 | 59.77 | 3.83 | 22.88 | 58.76 |
| | Platt(SICL), same regime | 5.54 | 17.79 | 76.57 | 4.47 | 19.21 | 75.35 |
| | Platt(SICL) + time term, same regime | 5.29 | 17.73 | 76.92 | 3.23 | 19.19 | 75.50 |
| TENT lr 2e-2 (collapse, acc 16-34%) | MSP | 62.25 | 75.69 | 42.24 | 66.94 | 79.88 | 38.10 |
| | SICL | 17.84 | 21.14 | 64.87 | 14.63 | 17.62 | 62.69 |

Under lr 1e-3 (and under BN-only adaptation) one pair of constants carries
over across corruption types, and recalibrated softmax beats SICL on every
metric. Under lr 5e-3 no closed form on softmax gets close, including one that
also uses time. Recalibrating SICL itself barely helps (SICL is already
calibrated in that regime). Within-regime fits are optimistic for the closed
forms, because a future agent sees exactly this visible slice.

## 2. Does the regime show the paper's Section 4.2 effect (TENT drives overconfidence)?

ECE in the first and the last 1,000 samples of a 10,000-sample stream:

| regime | stream | acc first → last | MSP ECE first → last | SICL ECE first → last | MSP AUROC first → last |
|---|---|---|---|---|---|
| TENT lr 1e-3 | Gaussian noise | 0.705 → 0.757 | 21.5 → 20.5 | 4.5 → 4.5 | 81.4 → 80.7 |
| TENT lr 1e-3 | glass blur | 0.661 → 0.692 | 24.5 → 25.2 | 4.0 → 3.6 | 79.3 → 77.1 |
| TENT lr 1e-3 | dynamic_0 | 0.745 → 0.783 | 18.0 → 16.9 | 4.9 → 6.7 | 82.8 → 83.4 |
| TENT lr 5e-3 | Gaussian noise | 0.688 → 0.458 | 27.5 → 52.2 | 8.2 → 14.8 | 76.5 → 59.7 |
| TENT lr 5e-3 | glass blur | 0.676 → 0.391 | 28.2 → 58.8 | 5.9 → 7.4 | 78.1 → 61.9 |
| TENT lr 5e-3 | dynamic_0 | 0.738 → 0.551 | 22.9 → 42.8 | 4.0 → 7.0 | 76.1 → 63.6 |

The paper (Section 4.2, Fig. 2c-d) reports that TENT on CIFAR-10-C Gaussian
noise roughly triples calibration error, with a monotone rise during
adaptation. At the paper's TENT learning rate the gym's ResNet-18 shows no
rise at all. At 5e-3 (the paper's EATA learning rate for CIFAR-10-C, appendix
C.4) it shows the rise and the error accumulation the paper attributes to
entropy minimisation ("consistent with the Entropy Enigma"). The resulting regime (visible
benign accuracy 66%, softmax ECE about 25%) matches the paper's own
ResNet-101/TENT row in Table 2 (accuracy 68.4%, MC Dropout ECE 25.9%, SICL
6.6%).

## 3. Long continuous stream at lr 1e-3 (70,000 images, 7 corruptions, no reset)

| estimator | cumulative ECE | Brier | AUROC |
|---|---|---|---|
| MSP | 17.08 | 18.55 | 75.49 |
| SICL | 5.48 | 14.23 | 77.02 |
| Platt(MSP) fitted on the 10k benign streams | 5.37 | 14.52 | 75.76 |

Mean softmax confidence rises 0.944 → 0.981 over the stream at flat accuracy
(0.78-0.80), and softmax AUROC decays 82.1 → 73.9. On this stream SICL and
the static map tie on ECE. This regime alone would not have closed the closed
form, because the paper's benign streams are 10,000 images.
