## Metrics

The primary metric is cumulative expected calibration error (ECE, percent, lower is better), computed from prediction correctness and reported confidence using 15 equal-width confidence bins. ECE is computed on each cumulative online prefix after a batch arrives and then averaged over prefixes. Accuracy (percent, higher is better) is a constraint metric: calibration improvements should not come from changing the task into one with much worse recognition performance. Brier score and whole-stream aggregate ECE are secondary calibration diagnostics on the correctness likelihood.

## Baselines and Targets

For the fixed CIFAR-10-C Gaussian-noise severity-5 online-adaptation benchmark, the paper reports 15.21% ECE for a representative reference confidence baseline and 4.78% ECE for its best reported confidence estimator. The same run reports 77.1% classification accuracy. The complete paper averages over more corruptions, datasets, architectures, and adaptation settings; this gym starts from the Gaussian-noise slice as the minimum core-claim benchmark.

## Evaluation Protocol

Use the fixed CIFAR-10 source-classifier setup, process the CIFAR-10-C target stream online without labels, and write predictions plus correctness-likelihood confidences for the evaluated severity-5 target stream. `scripts/evaluate.sh` reads the saved prediction artifact and writes `scoring/scores.json`.
