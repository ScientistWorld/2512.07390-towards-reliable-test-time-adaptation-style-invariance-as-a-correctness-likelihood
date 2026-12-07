# Experiment Overview

Both experiments use the same fixed source classifier and the same fixed online adaptation. The adaptation is entropy-minimisation TTA run hard enough to show the overconfidence growth that motivates the problem: as the stream goes on, softmax confidence rises while accuracy falls. Every method is scored on identical inputs and identical predictions, so the only thing that differs between methods is the confidence they attach to each prediction. Accuracy is reported in each experiment's `_meta` for context. It is the same for every method and is not scored.

Each experiment scores three properties of the confidence: calibration over time (cumulative online ECE, the paper's metric and the primary score), joint calibration and sharpness (Brier score), and per-instance informativeness (correctness AUROC). The last two make sure a confidence cannot win on calibration by being uninformative, for example a constant equal to the stream's accuracy.

## cifar10c_benign_tent
Is the confidence calibrated and informative while the classifier adapts to one severe corruption type at a time? Each stream holds a single CIFAR-10-C corruption type in i.i.d. order, and the model is reset between streams. The score is the mean over streams. The hidden test uses disjoint image identities and 8 corruption types absent from the visible slice, in hidden orders, so methods are measured on shifts they have not seen.

## cifar10c_dynamic_tent
Does the confidence stay reliable when the corruption type itself changes during adaptation? The streams switch among several severe corruption types in temporally correlated blocks of varying length, so both the input distribution and the model drift within a stream. The score is the mean over streams. The hidden test uses 3 hidden mixtures of the 8 held-out corruption types.

Each stream has 10,000 arrivals from its own 5,000-image pool. Benign streams traverse that pool twice in independent orders; dynamic streams sample without replacement within a corruption until its pool is exhausted. The split tests generalization to both new images and new corruption types. No runtime or agreement with published numbers is a scored quantity.
