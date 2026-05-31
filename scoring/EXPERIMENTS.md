# Experiment Overview

## cifar10c_gaussian_tent
This experiment tests calibration on a compact slice of the corruption benchmark. It asks whether a confidence estimator can produce calibrated correctness likelihoods while the classifier is adapting online to a fixed severe corruption stream. The primary score is cumulative online ECE, matching the paper's TTA metric. The experiment also reports classification accuracy so calibration gains can be judged against task performance. MC Dropout is included as an ensemble baseline, and MSP is reported as an additional sanity baseline when available.

## cifar10c_dynamic_tent
This experiment tests calibration under dynamic target streams. The stream moves among multiple severe CIFAR-10-C corruptions in temporally correlated blocks, so confidence estimates must remain useful as the target distribution changes during online adaptation. The primary score is cumulative online ECE, matching the paper's TTA metric. The experiment compares submitted confidence scores with the available baselines and reports task accuracy to ensure calibration is not improved by sacrificing recognition.
