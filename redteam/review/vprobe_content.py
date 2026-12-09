"""Review probe: SICL with the style term removed (confidence = 1 - gamma_content).

Keeps the relaxation (content-distortion) term only, with the reference's N = 20,
layer1 and sensitivity n = 64, to test whether style invariance itself carries the
correctness likelihood."""
import torch
from method.sicl import SICLEstimator


class ContentOnly(SICLEstimator):
    @torch.no_grad()
    def __call__(self, model, images, pred):
        model.eval()
        gen = torch.Generator(device=images.device)
        gen.manual_seed(self.seed * 100003 + self.step)
        self.step += 1
        feature = model.forward_until(images, self.layer)
        mu = feature.mean(dim=(2, 3), keepdim=True)
        sigma = feature.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()
        whitened = (feature - mu) / sigma
        white_std = whitened.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()
        content = torch.zeros(images.size(0), device=images.device)
        for _ in range(self.num_variants):
            torch.randn(mu.shape, generator=gen, device=images.device)
            torch.randn(sigma.shape, generator=gen, device=images.device)
            eps_content = torch.randn(feature.shape, generator=gen, device=images.device)
            distorted = sigma * (whitened + eps_content * white_std * self.sensitivity) + mu
            content += (model.forward_from(distorted, self.layer).argmax(1) == pred).float()
        return (1.0 - content / self.num_variants).clamp(0.0, 1.0)
