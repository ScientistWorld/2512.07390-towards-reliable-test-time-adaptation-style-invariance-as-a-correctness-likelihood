# Baselines

The baselines are owned by the evaluator and recomputed in every evaluation run, on the same adapted model, streams and predictions as every registered method:

- `msp`: softmax probability of the predicted class;
- `mc_dropout`: averaged softmax over 20 dropout passes (p = 0.3) at the classifier's dropout layer;
- `vanilla_ts`: softmax at one temperature fitted on held-out clean CIFAR-10 images.

The visible-slice copies live in `eval/train/worker.py` and the hidden-test copies in `eval/test/worker.py`. `scripts/baseline.sh` runs the visible evaluator, which always scores them.
