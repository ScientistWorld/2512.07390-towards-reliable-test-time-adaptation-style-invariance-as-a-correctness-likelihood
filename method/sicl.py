import torch


@torch.no_grad()
def sicl_confidence(model, images, num_variants=20, seed=0, sensitivity=3.0, return_parts=False):
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=images.device)
    generator.manual_seed(seed)
    logits, feature = model(images, return_feature=True)
    original_pred = logits.argmax(dim=1)

    mu = feature.mean(dim=(2, 3), keepdim=True)
    sigma = feature.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()
    style_scale = mu.squeeze(-1).squeeze(-1).std(dim=0, unbiased=False).view(1, -1, 1, 1).clamp_min(1e-4)

    style_matches = torch.zeros(images.size(0), device=images.device)
    content_matches = torch.zeros(images.size(0), device=images.device)
    whitened = (feature - mu) / sigma
    white_scale = whitened.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()

    for _ in range(num_variants):
        eps_mu = torch.randn(mu.shape, device=images.device, generator=generator)
        eps_sigma = torch.randn(sigma.shape, device=images.device, generator=generator)
        perturbed_mu = mu + style_scale * eps_mu
        perturbed_sigma = (sigma + style_scale * eps_sigma).clamp_min(1e-4)
        style_feature = perturbed_sigma * whitened + perturbed_mu
        style_pred = model(images, feature_override=style_feature).argmax(dim=1)
        style_matches += (style_pred == original_pred).float()

        content_noise = torch.randn(feature.shape, device=images.device, generator=generator) * white_scale * sensitivity
        content_feature = sigma * (whitened + content_noise) + mu
        content_pred = model(images, feature_override=content_feature).argmax(dim=1)
        content_matches += (content_pred == original_pred).float()

    gamma_style = style_matches / float(num_variants)
    gamma_content = content_matches / float(num_variants)
    confidence = gamma_style * (1.0 - gamma_content)
    if was_training:
        model.train()
    confidence = confidence.clamp(0.0, 1.0)
    if return_parts:
        return logits, confidence, gamma_style, gamma_content
    return logits, confidence


@torch.no_grad()
def msp_confidence(model, images):
    model.eval()
    logits = model(images)
    conf, _ = torch.softmax(logits, dim=1).max(dim=1)
    return logits, conf


@torch.no_grad()
def mc_dropout_confidence(model, images, num_variants=20):
    was_training = model.training
    model.eval()
    logits = model(images)
    original_pred = logits.argmax(dim=1)
    matches = torch.zeros(images.size(0), device=images.device)
    dropout_modules = []
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) or isinstance(module, torch.nn.Dropout2d):
            dropout_modules.append(module)
            module.train()
    for _ in range(num_variants):
        dropout_pred = model(images).argmax(dim=1)
        matches += (dropout_pred == original_pred).float()
    for module in dropout_modules:
        module.eval()
    if was_training:
        model.train()
    confidence = matches / float(num_variants)
    return logits, confidence
