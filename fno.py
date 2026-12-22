"""A Fourier Neural Operator written out by hand, so you can read every step.

`train_demo.py` uses the official neuraloperator library by default, as in the video.
Run it with --from-scratch to use this version instead. It is simpler and less accurate (see README).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierLayer(nn.Module):
    """Picture -> waves -> keep the slow ones, multiply them by learned numbers -> picture."""

    def __init__(self, channels, waves):
        super().__init__()
        self.waves = waves
        # One learned (channels x channels) table of complex numbers per kept wave.
        # Real pictures only need half the waves in x, but both signs in y: hence two blocks.
        shape = (channels, channels, waves, waves, 2)
        self.up = nn.Parameter(torch.randn(shape) / channels**2)
        self.down = nn.Parameter(torch.randn(shape) / channels**2)

    def forward(self, v):
        n, k = v.shape[-1], self.waves
        waves = torch.fft.rfft2(v)
        out = torch.zeros_like(waves)  # every wave we do not fill in stays zero
        mix = lambda w, table: torch.einsum("bixy,ioxy->boxy", w, torch.view_as_complex(table))
        out[:, :, :k, :k] = mix(waves[:, :, :k, :k], self.up)
        out[:, :, -k:, :k] = mix(waves[:, :, -k:, :k], self.down)
        return torch.fft.irfft2(out, s=(n, n))


class FNO(nn.Module):
    """Nothing here depends on the grid size. That is why it can run on a grid it never saw."""

    def __init__(self, channels=32, waves=12, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(1, channels, 1)  # 1 number per point -> 32
        self.fourier = nn.ModuleList([FourierLayer(channels, waves) for _ in range(layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in range(layers)])
        self.project = nn.Sequential(nn.Conv2d(channels, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, x):
        v = self.lift(x)
        for i, (fourier, pointwise) in enumerate(zip(self.fourier, self.pointwise)):
            v = fourier(v) + pointwise(v)
            if i < len(self.fourier) - 1:
                v = F.gelu(v)  # the bend
        return self.project(v)
