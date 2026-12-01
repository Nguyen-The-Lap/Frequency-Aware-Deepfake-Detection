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
from typing import Optional, Tuple

import torch
from torch import nn


# Cache for DCT matrices to avoid recomputation
_dct_matrix_cache: dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def dct_matrix(size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Compute orthonormal DCT-II matrix with caching.

    Args:
        size: Matrix dimension (must be positive).
        device: Target device.
        dtype: Target dtype.

    Returns:
        DCT matrix of shape (size, size).
    """
    if size <= 0:
        raise ValueError("size must be positive")

    device = device or torch.device("cpu")
    dtype = dtype or torch.float32
    key = (size, device, dtype)

    if key not in _dct_matrix_cache:
        n = torch.arange(size, device=device, dtype=dtype)
        k = n[:, None]
        matrix = torch.cos(math.pi / size * (n[None, :] + 0.5) * k)
        scale = torch.full((size,), math.sqrt(2.0 / size), device=device, dtype=dtype)
        scale[0] = math.sqrt(1.0 / size)
        _dct_matrix_cache[key] = matrix * scale[:, None]

    return _dct_matrix_cache[key]


def idct_matrix(size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Inverse orthonormal DCT-II matrix (equals transpose of forward matrix).

    Args:
        size: Matrix dimension (must be positive).
        device: Target device.
        dtype: Target dtype.

    Returns:
        Inverse DCT matrix of shape (size, size).
    """
    if size <= 0:
        raise ValueError("size must be positive")
    return dct_matrix(size, device, dtype).T


def clear_dct_cache() -> None:
    """Clear the DCT matrix cache. Useful for memory management in long-running processes."""
    _dct_matrix_cache.clear()


class FrequencyBands(nn.Module):
    """Radial frequency band decomposition using DCT, FFT, or SRM.

    Args:
        low: Lower radial threshold (0 < low < high < 1).
        high: Upper radial threshold.
        method: Transform method - "dct", "fft", or "srm".
        selected_bands: Subset of {"low", "mid", "high"} to include.
    """

    VALID_BANDS = ("low", "mid", "high")
    VALID_METHODS = ("dct", "fft", "srm")

    def __init__(
        self,
        low: float = 0.12,
        high: float = 0.35,
        method: str = "dct",
        selected_bands: Optional[tuple[str, ...]] = None,
    ):
        super().__init__()
        if not 0 < low < high < 1:
            raise ValueError("Require 0 < low < high < 1")
        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {self.VALID_METHODS}")
        self.low = float(low)
        self.high = float(high)
        self.method = method
        self.selected_bands = tuple(selected_bands or self.VALID_BANDS)
        if not self.selected_bands or set(self.selected_bands) - set(self.VALID_BANDS):
            raise ValueError(f"selected_bands must be a non-empty subset of {self.VALID_BANDS}")

    def masks(
        self,
        size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Return mutually exclusive and exhaustive radial masks.

        For DCT: coords range from 0 (DC) to 1 (Nyquist bin). Radius normalized by sqrt(2),
        so corner (1,1) has radius 1.0.

        For FFT: coords range from -1 to ~1 after fftshift. Radius uses same normalization,
        so corner has radius < 1.0 (depends on grid size). This means identical thresholds
        select different proportions; thresholds are method-specific hyperparameters.

        Args:
            size: Spatial dimension (must be positive).
            device: Target device.
            dtype: Target dtype.

        Returns:
            Tensor of shape (3, size, size) with one-hot bands [low, mid, high].
        """
        if size <= 0:
            raise ValueError("size must be positive")

        dtype = dtype or torch.float32
        if self.method == "dct":
            coords = torch.arange(size, device=device, dtype=dtype) / max(size - 1, 1)
        else:
            coords = 2 * (torch.arange(size, device=device, dtype=dtype) - size // 2) / size
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square()) / math.sqrt(2)
        return torch.stack((
            radius < self.low,
            (radius >= self.low) & (radius < self.high),
            radius >= self.high,
        )).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frequency transform and select bands.

        Args:
            x: Input tensor of shape (B, C, H, W) with H == W.

        Returns:
            Tensor of shape (B, C * len(selected_bands), H, W).
        """
        if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
            raise ValueError("Frequency transform expects square BCHW input")
        size = x.shape[-1]

        if self.method == "srm":
            return self._srm_forward(x, size)

        masks = self.masks(size, x.device, x.dtype)

        if self.method == "dct":
            basis = dct_matrix(size, x.device, x.dtype)
            # Efficient DCT: coeff = basis @ x @ basis.T
            coeff = torch.matmul(torch.matmul(basis, x), basis.T)
            separated = coeff[:, None] * masks[None, :, None, :, :]
        else:  # fft
            # Return coefficient magnitudes in frequency domain for consistency with DCT
            coeff = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
            radial_masks = masks[:, None, :, :]
            masked = coeff[:, None] * radial_masks[None]
            separated = masked.abs()  # Magnitude: real-valued, comparable to DCT coefficients

        band_indices = [{"low": 0, "mid": 1, "high": 2}[name] for name in self.selected_bands]
        return separated[:, band_indices].flatten(1, 2)

    def _srm_forward(self, x: torch.Tensor, size: int) -> torch.Tensor:
        """Apply SRM filters (spatial domain)."""
        kernels = torch.tensor(
            [
                [[0, 0, 0], [0, 1, 0], [0, 0, -1]],
                [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
                [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
            ],
            device=x.device,
            dtype=x.dtype,
        ).div_(4)
        # Expand to input channels
        weight = kernels[:, None].repeat(x.shape[1], 1, 1, 1)
        # Apply each kernel as separate channel
        out = torch.nn.functional.conv2d(x, weight, padding=1, groups=x.shape[1])
        # out shape: (B, C * 3, H, W) - already matches expected format
        band_indices = [{"low": 0, "mid": 1, "high": 2}[name] for name in self.selected_bands]
        # Reshape to select bands: (B, C, 3, H, W) -> select -> flatten
        out = out.view(x.shape[0], x.shape[1], 3, size, size)
        return out[:, :, band_indices].flatten(1, 2)


class FrequencyCNN(nn.Module):
    """Small CNN for frequency branch feature extraction.

    Args:
        width: Base channel width.
        feature_dim: Output feature dimension.
        in_channels: Number of input channels (C * num_bands).
    """

    def __init__(
        self,
        width: int = 16,
        feature_dim: int = 128,
        in_channels: int = 9,
    ):
        super().__init__()
        if width <= 0 or feature_dim <= 0 or in_channels <= 0:
            raise ValueError("width, feature_dim, and in_channels must be positive")

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(width * 4, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from frequency representation.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Feature tensor of shape (B, feature_dim).
        """
        return self.projection(self.features(x).flatten(1))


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
