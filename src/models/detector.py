import torch
from torch import nn
from typing import Optional, Tuple

from .frequency import FrequencyBands, FrequencyCNN


class DeepfakeDetector(nn.Module):
    """Binary deepfake detector with RGB, frequency, or fused branches.

    Args:
        kind: Model variant - "rgb", "frequency", or "dual".
        pretrained: Whether to use ImageNet pretrained weights for RGB branch.
        fusion: Fusion method for dual branch - "concat" or "gated".
        num_classes: Number of output classes (default 2 for binary).
        frequency_dim: Feature dimension for frequency branch.
        frequency_method: Frequency transform method - "dct", "fft", or "srm".
        low: Lower radial threshold for frequency bands.
        high: Upper radial threshold for frequency bands.
        selected_bands: Subset of frequency bands to use.
    """

    VALID_KINDS = ("rgb", "frequency", "dual")
    VALID_FUSIONS = ("concat", "gated")

    def __init__(
        self,
        kind: str = "rgb",
        pretrained: bool = True,
        fusion: str = "concat",
        num_classes: int = 2,
        frequency_dim: int = 128,
        frequency_method: str = "dct",
        low: float = 0.12,
        high: float = 0.35,
        selected_bands: Optional[Tuple[str, ...]] = None,
    ):
        super().__init__()

        if kind not in self.VALID_KINDS:
            raise ValueError(f"kind must be one of {self.VALID_KINDS}")
        if fusion not in self.VALID_FUSIONS:
            raise ValueError(f"fusion must be one of {self.VALID_FUSIONS}")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if frequency_dim <= 0:
            raise ValueError("frequency_dim must be positive")

        self.kind = kind
        self.fusion = fusion

        # RGB branch (EfficientNet-B0)
        if kind in {"rgb", "dual"}:
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.rgb = efficientnet_b0(weights=weights)
            rgb_dim = self.rgb.classifier[1].in_features
            self.rgb.classifier = nn.Identity()
            self.rgb_dim = rgb_dim

        # Frequency branch
        if kind in {"frequency", "dual"}:
            self.bands = FrequencyBands(
                low=low,
                high=high,
                method=frequency_method,
                selected_bands=selected_bands,
            )
            self.frequency = FrequencyCNN(
                feature_dim=frequency_dim,
                in_channels=3 * len(self.bands.selected_bands),
            )
            self.frequency_dim = frequency_dim

        # Classifier head
        if kind == "rgb":
            combined = self.rgb_dim
        elif kind == "frequency":
            combined = self.frequency_dim
        elif fusion == "concat":
            combined = self.rgb_dim + self.frequency_dim
        else:  # gated fusion
            combined = self.rgb_dim
            self.frequency_projection = nn.Linear(self.frequency_dim, self.rgb_dim)
            self.gate = nn.Linear(self.rgb_dim * 2, self.rgb_dim)

        self.classifier = nn.Linear(combined, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Logits of shape (B, num_classes).
        """
        if self.kind == "rgb":
            features = self.rgb(x)
        elif self.kind == "frequency":
            features = self.frequency(self.bands(x))
        else:  # dual
            rgb = self.rgb(x)
            freq = self.frequency(self.bands(x))
            if self.fusion == "concat":
                features = torch.cat((rgb, freq), dim=1)
            else:  # gated
                projected = self.frequency_projection(freq)
                gate = torch.sigmoid(self.gate(torch.cat((rgb, projected), dim=1)))
                features = gate * rgb + (1 - gate) * projected

        return self.classifier(features)
