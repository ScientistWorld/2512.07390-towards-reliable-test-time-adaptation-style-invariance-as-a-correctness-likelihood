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
- Streams: benign and dynamic. The hidden test uses disjoint image identities and 8 corruption types never seen on the visible slice; full test assets are confined to eval/test/.
- Ranked method: registered as `outputs/sicl/`. See `briefing/evaluation.md` for the interface.
