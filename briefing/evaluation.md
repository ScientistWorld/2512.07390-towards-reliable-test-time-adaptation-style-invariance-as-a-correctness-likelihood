## Metrics

The primary metric is cumulative expected calibration error (ECE, percent, lower is better), computed from prediction correctness and reported confidence using 15 equal-width confidence bins. Following the paper's TTA protocol, ECE is computed on each cumulative online prefix after a batch arrives and then averaged over prefixes. Accuracy (percent, higher is better) is a constraint metric: calibration improvements should not come from changing the task into one with much worse recognition performance. Brier score and whole-stream aggregate ECE are secondary calibration diagnostics on the correctness likelihood.

## Baselines and Targets

The paper reports, for CIFAR-10-C Gaussian noise severity 5 with TENT adaptation, 15.21% ECE for MC Dropout and 4.78% ECE for its reported confidence estimator. The same TTA run reports 77.1% classification accuracy. The complete paper averages over more corruptions, datasets, architectures, and adaptation methods; this gym starts from the Gaussian-noise slice as the minimum core-claim benchmark.

## Evaluation Protocol

Train a CIFAR-10 source classifier on the CIFAR-10 training split, adapt it online on the CIFAR-10-C target stream without labels, and write predictions plus correctness-likelihood confidences for the evaluated severity-5 target stream. `scripts/evaluate.sh` reads the saved prediction artifact and writes `scoring/scores.json`.
