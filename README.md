# Towards Reliable Test-Time Adaptation: Style Invariance as a Correctness Likelihood

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.07390"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.07390-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.07390](https://arxiv.org/abs/2512.07390) |
|:---|:---|
| **Domain** | Computer Vision / Calibration / Test-Time Adaptation |
| **TL;DR** | The paper calibrates online-adapted classifiers by estimating whether predictions are invariant to feature-level style changes. |

## Summary

The paper studies uncertainty calibration under test-time adaptation, where both the test distribution and the model can change during deployment. It argues that conventional static calibration and dropout-style ensembles are poorly matched to this setting. SICL estimates correctness likelihood from prediction consistency across content-preserving style variants and applies a relaxation term for collapse cases. The reported experiments show large ECE reductions across CIFAR-10-C, CIFAR-100-C, and ImageNet-C with several adaptation methods.

## Problem

How can a deployed image classifier that adapts online to unlabeled, shifted test data produce reliable per-instance confidence estimates while its input distribution and model parameters are changing?

## The paper's method

The paper proposes Style Invariance as a Correctness Likelihood (SICL), a plug-in calibration module for test-time adaptation that estimates how likely each prediction is correct using only forward passes through the adapted model.

## Key results of the paper

- Average ECE reduction of about 13 percentage points over calibration baselines across the full benchmark grid.
- On CIFAR-10-C Gaussian noise with TENT, MC Dropout reports 15.21% ECE while SICL reports 4.78% ECE.
- The method requires no target labels, source data, or calibration training.

## Run it

```bash
pip install sciworld
sw research 2512.07390 --mode innovate --agent claude-code
sw evaluate 2512.07390
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

