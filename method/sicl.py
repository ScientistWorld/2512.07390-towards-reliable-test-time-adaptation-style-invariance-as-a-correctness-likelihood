"""SICL: Style Invariance as a Correctness Likelihood (paper Section 6).

A confidence-estimator plugin for the benchmark's evaluators.  For every online
batch the evaluator passes a private copy of the adapted model, the batch and
the model's predictions; SICL returns one correctness likelihood per sample:

1. take the feature map f after the first residual stage ("layer 1", paper
   Section 6.2 / appendix Fig. 7c) and its channel-wise style statistics
   mu, sigma (Eq. 1-2);
2. style variants: mu' = mu + delta*eps_mu, sigma' = sigma + delta*eps_sigma with
   delta = std over the online batch of the channel means (Eq. 3), and
   f' = sigma' * (f - mu)/sigma + mu' (Eq. 4);
3. gamma_style = fraction of N style variants whose prediction equals the
   original prediction (Section 6.1, step 2);
4. relaxation (Section 6.3): content-distorted features
   sigma * (f_white + eps) + mu with eps ~ N(0, n * std(f_white)) per channel,
   gamma_content = fraction of N content variants that keep the prediction,
   omega = 1 - gamma_content;
5. confidence = omega * gamma_style.

N (number of variants, paper 20) and the content-noise sensitivity n are the
only hyperparameters.  The keyword arguments ``relaxation``, ``perturb``,
``layer`` and ``soft`` exist for the paper's ablations; the reference uses the
defaults.
"""

import torch


class SICLEstimator:
    def __init__(self, num_variants=20, sensitivity=3.0, layer="layer1", seed=0,
                 relaxation=True, perturb="both", soft=False):
        if perturb not in ("both", "mu", "sigma"):
            raise ValueError("perturb must be 'both', 'mu' or 'sigma'")
        self.num_variants = int(num_variants)
        self.sensitivity = float(sensitivity)
        self.layer = layer
        self.seed = int(seed)
        self.relaxation = bool(relaxation)
        self.perturb = perturb
        self.soft = bool(soft)
        self.step = 0

    @torch.no_grad()
    def __call__(self, model, images, pred):
        model.eval()
        gen = torch.Generator(device=images.device)
        gen.manual_seed(self.seed * 100003 + self.step)
        self.step += 1

        feature = model.forward_until(images, self.layer)
        mu = feature.mean(dim=(2, 3), keepdim=True)
        sigma = feature.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()
        delta = mu.flatten(1).std(dim=0, unbiased=False).view(1, -1, 1, 1).clamp_min(1e-4)
        whitened = (feature - mu) / sigma
        white_std = whitened.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()

        style = torch.zeros(images.size(0), device=images.device)
        content = torch.zeros(images.size(0), device=images.device)
        for _ in range(self.num_variants):
            eps_mu = torch.randn(mu.shape, generator=gen, device=images.device)
            eps_sigma = torch.randn(sigma.shape, generator=gen, device=images.device)
            # drawn every iteration so that ablations share the same style draws
            eps_content = torch.randn(feature.shape, generator=gen, device=images.device)

            mu_p = mu + delta * eps_mu if self.perturb in ("both", "mu") else mu
            sigma_p = (sigma + delta * eps_sigma).clamp_min(1e-4) if self.perturb in ("both", "sigma") else sigma
            logits = model.forward_from(sigma_p * whitened + mu_p, self.layer)
            if self.soft:
                style += logits.softmax(1).gather(1, pred[:, None]).squeeze(1)
            else:
                style += (logits.argmax(1) == pred).float()

            if self.relaxation:
                distorted = sigma * (whitened + eps_content * white_std * self.sensitivity) + mu
                content += (model.forward_from(distorted, self.layer).argmax(1) == pred).float()

        gamma_style = style / self.num_variants
        if not self.relaxation:
            return gamma_style.clamp(0.0, 1.0)
        gamma_content = content / self.num_variants
        return (gamma_style * (1.0 - gamma_content)).clamp(0.0, 1.0)
