# Scientist Constraints

## Model
Use the benchmark's fixed compact CIFAR source-classifier configuration for comparisons. The claim concerns calibration during adaptation, not gains from changing to a larger or externally pretrained classifier.

## Data
Use only CIFAR-10 training data for source training and CIFAR-10-C severity 5 for the target streams. `cifar10c_gaussian_tent` uses Gaussian noise; `cifar10c_dynamic_tent` uses temporally correlated blocks sampled from the 15 CIFAR-10-C corruption types. Do not add external labeled data, use CIFAR-10-C labels during adaptation, or tune on the target labels.

## Evaluation
Report confidence for every evaluated target sample and score through `scripts/evaluate.sh`. Do not modify `eval/` when claiming improvement; improvements should appear through changed saved predictions/confidences.

The packaged benchmark uses 10,000 target samples per selected stream. Future methods may change the confidence-estimation algorithm, but comparisons should keep the source model, target stream, and evaluator fixed.

## Compliance Checklist
- [ ] Uses the fixed compact CIFAR source classifier, not a larger backbone
- [ ] Uses CIFAR-10 train only for supervised source training
- [ ] Uses CIFAR-10-C Gaussian noise severity 5 labels only inside evaluation
- [ ] `scripts/evaluate.sh` is unchanged for submitted scores
