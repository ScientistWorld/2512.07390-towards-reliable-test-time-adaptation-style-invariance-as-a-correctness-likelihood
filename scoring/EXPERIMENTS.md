# Experiment Overview

## cifar10c_gaussian_tent
This experiment tests the central calibration claim on a compact slice of the paper's corruption benchmark. It asks whether a confidence estimator can produce calibrated correctness likelihoods while the classifier is adapting online to a fixed severe corruption stream. The experiment also reports classification accuracy so calibration gains can be judged against task performance. The compact-run MC Dropout diagnostic is documented in `PROGRESS.md` but is not scored against the paper baseline because it was not numerically comparable in this reproduction.
