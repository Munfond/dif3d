from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ReferenceSetEncoder(nn.Module):
    """Encode the bank and pool only the selected reference members."""

    def __init__(self, width):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(16 * width, 4 * width),
        )

    def forward(self, references, member_valid):
        batch, shots = references.shape[:2]
        embed = self.features(references.flatten(0, 1)).reshape(batch, shots, -1)
        valid = member_valid.unsqueeze(-1).to(embed.dtype)
        return (embed * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


class ConditionedBlock(nn.Module):
    def __init__(self, channels_in, channels_out, context):
        super().__init__()
        self.first = nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels_out)
        self.norm2 = nn.GroupNorm(8, channels_out)
        self.second = nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(context, channels_out * 2))
        self.skip = nn.Identity() if channels_in == channels_out else nn.Conv2d(channels_in, channels_out, 1)

    def forward(self, signal, context):
        scale, bias = self.condition(context).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        mapped = self.norm1(self.first(signal))
        mapped = self.second(F.silu(mapped * (scale + 1) + bias))
        return self.skip(signal) + F.silu(self.norm2(mapped))


class ResidualUNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        context = 4 * width
        self.references = ReferenceSetEncoder(width)
        self.register_buffer("time_freq", torch.exp(
            -math.log(10000) * torch.arange(context // 2, dtype=torch.float32) / (context // 2 - 1)
        ))
        self.time = nn.Sequential(nn.Linear(context, context), nn.SiLU(), nn.Linear(context, context))
        self.proj = nn.Conv2d(5, width, 3, padding=1)
        self.encode1 = ConditionedBlock(width, width, context)
        self.down1 = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.encode2 = ConditionedBlock(2 * width, 2 * width, context)
        self.down2 = nn.Conv2d(2 * width, 4 * width, 4, stride=2, padding=1)
        self.middle = ConditionedBlock(4 * width, 4 * width, context)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
        self.decode2 = ConditionedBlock(4 * width, 2 * width, context)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.decode1 = ConditionedBlock(2 * width, width, context)
        self.head = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))

    def noise(self, noisy, t, condition, reference_embedding):
        phase = t.float().unsqueeze(1) * self.time_freq.unsqueeze(0)
        context = self.time(torch.cat((phase.sin(), phase.cos()), dim=1)) + reference_embedding
        first = self.encode1(self.proj(torch.cat((noisy, condition), dim=1)), context)
        second = self.encode2(self.down1(first), context)
        center = self.middle(self.down2(second), context)
        coarse = self.decode2(torch.cat((self.up2(center), second), dim=1), context)
        fine = self.decode1(torch.cat((self.up1(coarse), first), dim=1), context)
        return self.head(fine)

    def forward(self, noisy, t, condition, references, member_valid):
        return self.noise(noisy, t, condition, self.references(references, member_valid))


class DiffusionScheduler(nn.Module):
    def __init__(self, steps):
        super().__init__()
        timeline = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        cumulative = torch.cos((timeline + 0.008) / 1.008 * (math.pi / 2)).square()
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-5, 0.999).float()
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def training_loss(self, model, condition, references, member_valid, residual, *, generator=None):
        support = condition[:, 3:4]
        t = torch.randint(len(self.alpha_bar), (len(condition),), device=condition.device, generator=generator)
        alpha = self.alpha_bar[t].view(-1, 1, 1, 1)
        noise = torch.randn(residual.shape, device=residual.device, generator=generator)
        noisy = (alpha.sqrt() * residual + (1 - alpha).sqrt() * noise) * support
        predicted = model(noisy, t, condition, references, member_valid)
        loss = (predicted.float() - noise).square() * support
        return (loss.flatten(1).sum(dim=1) / support.flatten(1).sum(dim=1).clamp_min(1)).mean()

    @torch.inference_mode()
    def sample(self, model, condition, references, member_valid, *, steps, seed):
        if not 2 <= steps <= len(self.alpha_bar):
            raise ValueError("Sampling steps must be between 2 and the training diffusion steps")
        generator = torch.Generator(device=condition.device).manual_seed(seed)
        support = condition[:, 3:4]
        x = torch.randn(support.shape, device=condition.device, generator=generator) * support
        indices = torch.linspace(len(self.alpha_bar) - 1, 0, steps).round().long().tolist()
        embedding = model.references(references, member_valid)
        for i, index in enumerate(indices):
            t = torch.full((len(condition),), index, device=condition.device, dtype=torch.long)
            alpha = self.alpha_bar[index]
            noise = model.noise(x, t, condition, embedding) * support
            clean = ((x - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-2.5, 2.5) * support
            if i + 1 == len(indices):
                return clean
            next_alpha = self.alpha_bar[indices[i + 1]]
            noise = (x - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            x = (next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise) * support
        raise RuntimeError("Empty diffusion schedule")
