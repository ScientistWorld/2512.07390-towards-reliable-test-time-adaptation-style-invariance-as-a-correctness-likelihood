## Key Contribution

The paper proposes Style Invariance as a Correctness Likelihood (SICL), a plug-in calibration module for test-time adaptation that estimates how likely each prediction is correct using only forward passes through the adapted model.

## Approach

SICL extracts an early feature map, treats channel-wise mean and standard deviation as style statistics, and creates multiple feature-level style variants by perturbing those statistics with Gaussian noise. The initial confidence is the fraction of variants whose predicted class matches the original prediction. To handle model collapse, it also perturbs whitened feature content and multiplies the style consistency by a relaxation weight, `1 - content_consistency`, penalizing predictions that stay unchanged even when content is distorted.

## Main Claims

The primary claim is that style-invariance-based confidence substantially reduces ECE in TTA streams compared with temperature-scaling and ensemble baselines, without source data, extra training, or backpropagation in the calibration module. Secondary claims are that the method works across benign and dynamic streams, multiple TTA methods, CIFAR/ImageNet corruption benchmarks, CNN and ViT backbones, and that the style-perturbation and relaxation components both matter.
