"""Kitten32. A small unconditional velocity-prediction diffusion model."""
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'kitten32.safetensors'
SCALE = 80.0


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(8, cout, affine=False)
        self.film = nn.Linear(128, 2 * cout)
        self.out = nn.Conv2d(cout, cout, 3, padding=1)

    def forward(self, x, emb):
        h = self.norm(self.conv(F.silu(x)))
        gain, bias = self.film(emb)[:, :, None, None].chunk(2, dim=1)
        return self.skip(x) + self.out(F.silu(h * (1 + gain) + bias))


class Kitten(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('freq', math.pi * torch.arange(1, 17).float())
        self.time = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.stem = nn.Conv2d(3, 32, 3, padding=1)
        self.high = Block(32, 32)
        self.down = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.mid = Block(64, 64)
        self.low = nn.Conv2d(64, 96, 3, stride=2, padding=1)
        self.center = nn.ModuleList(Block(96, 96) for _ in range(3))
        self.up1 = nn.Conv2d(96, 64, 3, padding=1)
        self.decode1 = Block(128, 64)
        self.refine = Block(64, 64)
        self.up2 = nn.Conv2d(64, 32, 3, padding=1)
        self.decode2 = Block(64, 32)
        self.head = nn.Sequential(nn.SiLU(), nn.Conv2d(32, 3, 3, padding=1))

    def forward(self, x, t):
        phase = t[:, None] * self.freq[None]
        emb = self.time(torch.cat((phase.sin(), phase.cos()), dim=1))
        a = self.high(self.stem(x), emb)
        b = self.mid(self.down(a), emb)
        h = self.low(b)
        for block in self.center:
            h = block(h, emb)
        h = self.up1(F.interpolate(h, scale_factor=2, mode='nearest'))
        h = self.refine(self.decode1(torch.cat((h, b), 1), emb), emb)
        h = self.up2(F.interpolate(h, scale_factor=2, mode='nearest'))
        return self.head(self.decode2(torch.cat((h, a), 1), emb))


def load_model(device, weights=WEIGHTS):
    model = Kitten()
    model.load_state_dict(load_file(str(weights), device='cpu'))
    return model.eval().to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def generate(model, seed=42, count=16, steps=40, device='cpu'):
    # Fixed CPU random stream for the same initial noise on CPU and CUDA.
    rng = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.randn((count, 3, 32, 32), generator=rng).to(
        device=device, memory_format=torch.channels_last)
    angle = math.pi / (2 * steps)
    c, s = math.cos(angle), math.sin(angle)
    for i in range(steps, 0, -1):
        t = torch.full((count,), i / steps, device=device)
        # Deterministic DDIM rotation from t to t - 1/steps using velocity.
        v = model(x, t)
        x = c * x - s * v
    return (127.5 + x * SCALE).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
