"""Differentiable orthonormal 2D DCT/FFT and radial low/mid/high frequency bands.

Mathematical conventions:
- DCT-II: Orthonormal separable transform. Coefficient (u,v) uses basis cos(pi/size * (n+0.5)*k).
  Axes normalized from DC (0) to Nyquist (1). Radial coordinate r = sqrt(x^2 + y^2) / sqrt(2).
  Returns real-valued DCT coefficients in frequency domain.
- FFT: Orthonormal 2D FFT with fftshift. Frequency bins centered at DC.
  Axes normalized from -1 to 1 (approximately). Same radial normalization.
  Returns magnitude of FFT coefficients in frequency domain (for comparability with DCT).
- SRM: Three fixed 3x3 residual filters (Steganalysis Rich Models inspired).
  Returns spatial-domain filtered residuals (different representation; documented).
"""
import math

import torch
from torch import nn


def dct_matrix(size: int, device=None, dtype=None):
    n = torch.arange(size, device=device, dtype=dtype or torch.float32)
    k = n[:, None]
    matrix = torch.cos(math.pi / size * (n[None, :] + 0.5) * k)
    scale = torch.full((size,), math.sqrt(2.0 / size), device=device, dtype=dtype or torch.float32)
    scale[0] = math.sqrt(1.0 / size)
    return matrix * scale[:, None]


def idct_matrix(size: int, device=None, dtype=None):
    """Inverse orthonormal DCT-II matrix (equals transpose of forward matrix)."""
    return dct_matrix(size, device, dtype).T


class FrequencyBands(nn.Module):
    def __init__(self, low=0.12, high=0.35, method="dct", selected_bands=None):
        super().__init__()
        if not 0 < low < high < 1:
            raise ValueError("Require 0 < low < high < 1")
        if method not in {"dct", "fft", "srm"}:
            raise ValueError("method must be dct, fft, or srm")
        self.low, self.high = low, high
        self.method = method
        self.selected_bands = tuple(selected_bands or ("low", "mid", "high"))
        if not self.selected_bands or set(self.selected_bands) - {"low", "mid", "high"}:
            raise ValueError("selected_bands must be a non-empty subset of low, mid, high")

    def masks(self, size, device=None, dtype=None):
        """Return mutually exclusive and exhaustive radial masks.

        For DCT: coords range from 0 (DC) to 1 (Nyquist bin). Radius normalized by sqrt(2),
        so corner (1,1) has radius 1.0.

        For FFT: coords range from -1 to ~1 after fftshift. Radius uses same normalization,
        so corner has radius < 1.0 (depends on grid size). This means identical thresholds
        select different proportions; thresholds are method-specific hyperparameters.
        """
        dtype = dtype or torch.float32
        if self.method == "dct":
            coords = torch.arange(size, device=device, dtype=dtype) / max(size - 1, 1)
        else:
            coords = 2 * (torch.arange(size, device=device, dtype=dtype) - size // 2) / size
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square()) / math.sqrt(2)
        return torch.stack((radius < self.low, (radius >= self.low) & (radius < self.high),
                            radius >= self.high)).to(dtype)

    def forward(self, x):
        if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
            raise ValueError("Frequency transform expects square BCHW input")
        size = x.shape[-1]
        if self.method == "srm":
            kernels = torch.tensor([
                [[0, 0, 0], [0, 1, 0], [0, 0, -1]],
                [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
                [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
            ], device=x.device, dtype=x.dtype).div_(4)
            weight = kernels[:, None].repeat(x.shape[1], 1, 1, 1)
            return torch.nn.functional.conv2d(x, weight, padding=1, groups=x.shape[1])
        masks = self.masks(size, x.device, x.dtype)
        if self.method == "dct":
            basis = dct_matrix(size, x.device, x.dtype)
            coeff = torch.matmul(torch.matmul(basis, x), basis.T)
            separated = coeff[:, None] * masks[None, :, None, :, :]
        else:  # fft
            # Return coefficient magnitudes in frequency domain for consistency with DCT
            coeff = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
            radial_masks = masks[:, None, :, :]
            masked = coeff[:, None] * radial_masks[None]
            separated = masked.abs()  # Magnitude: real-valued, comparable to DCT coefficients
        indices = [{"low": 0, "mid": 1, "high": 2}[name] for name in self.selected_bands]
        return separated[:, indices].flatten(1, 2)


class FrequencyCNN(nn.Module):
    def __init__(self, width=16, feature_dim=128, in_channels=9):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Conv2d(width, width * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(width * 4, feature_dim)

    def forward(self, x):
        return self.projection(self.features(x).flatten(1))
