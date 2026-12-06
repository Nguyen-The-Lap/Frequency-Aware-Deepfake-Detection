import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.manifest import FrameDataset, validate_split_manifests
from src.datasets.lineage import candidate_pairs, hamming_hex, image_phash, sha256_file
from src.evaluation.metrics import aggregate_video_predictions, evaluate_predictions
from src.models.detector import DeepfakeDetector
from src.models.frequency import FrequencyBands


def _manifest(tmp_path, name, video, label):
    image = tmp_path / f"{name}.jpg"
    assert cv2.imwrite(str(image), np.full((24, 24, 3), 127, np.uint8))
    csv = tmp_path / f"{name}.csv"
    pd.DataFrame(
        [{"image_path": str(image), "label": label, "video_id": video}]
    ).to_csv(csv, index=False)
    return csv


def test_manifest_loader_and_frame_dataset(tmp_path):
    csv = _manifest(tmp_path, "one", "vid1", "REAL")
    ds = FrameDataset(csv, image_size=16)
    sample = ds[0]
    assert sample["image"].shape == (3, 16, 16)
    assert sample["label"].item() == 0
    assert sample["video_id"] == "vid1"


def test_video_leakage_rejected(tmp_path):
    a = _manifest(tmp_path, "a", "same-video", "REAL")
    b = _manifest(tmp_path, "b", "same-video", "FAKE")
    with pytest.raises(ValueError, match="Video leakage"):
        validate_split_manifests({"train": a, "test": b})


def test_frequency_branch_cpu_forward_and_gradient():
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    bands = FrequencyBands()(x)
    assert bands.shape == (2, 9, 32, 32)
    bands.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    model = DeepfakeDetector("frequency", pretrained=False)
    logits = model(x.detach())
    assert logits.shape == (2, 2)


@pytest.mark.parametrize("size", [8, 16, 32])
def test_dct_masks_are_partition_and_cover_dc(size):
    layer = FrequencyBands(low=0.12, high=0.35)
    masks = layer.masks(size)
    assert masks.shape == (3, size, size)
    assert torch.equal(masks.sum(0), torch.ones(size, size))
    assert masks[0, 0, 0] == 1
    constant = torch.ones(1, 1, size, size)
    bands = layer(constant)
    assert bands.shape == (1, 3, size, size)
    assert torch.isfinite(bands).all()


def test_selected_frequency_band_channels_and_gradient():
    x = torch.rand(2, 3, 16, 16, requires_grad=True)
    y = FrequencyBands(selected_bands=("high",))(x)
    assert y.shape == (2, 3, 16, 16)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()


def test_hashing_and_candidate_generation(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    pixels = np.zeros((40, 40, 3), dtype=np.uint8)
    pixels[8:30, 10:32] = 220
    assert cv2.imwrite(str(a), pixels) and cv2.imwrite(str(b), pixels)
    assert sha256_file(a) == sha256_file(b)
    ah, bh = image_phash(a), image_phash(b)
    assert hamming_hex(ah, bh) == 0
    assert candidate_pairs([ah, bh]) == [(0, 1)]


def test_source_group_cross_split_rejected(tmp_path):
    a, b = tmp_path / "train.csv", tmp_path / "test.csv"
    image = tmp_path / "shared.jpg"
    assert cv2.imwrite(str(image), np.zeros((10, 10, 3), np.uint8))
    pd.DataFrame(
        [
            {
                "image_path": str(image),
                "label": 0,
                "video_id": "real-1",
                "source_group_id": "source-1",
            }
        ]
    ).to_csv(a, index=False)
    pd.DataFrame(
        [
            {
                "image_path": str(image),
                "label": 1,
                "video_id": "fake-1",
                "source_group_id": "source-1",
            }
        ]
    ).to_csv(b, index=False)
    with pytest.raises(ValueError, match="source_group_id"):
        validate_split_manifests({"train": a, "test": b})


@pytest.mark.parametrize("method", ["dct", "fft", "srm"])
def test_frequency_ablation_frontends(method):
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    result = FrequencyBands(method=method)(x)
    assert result.shape == (2, 9, 32, 32)
    result.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_metrics_frame_and_video_level():
    result = evaluate_predictions([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert result["accuracy"] == 1.0 and result["roc_auc"] == 1.0
    videos = aggregate_video_predictions(
        ["a", "a", "b", "b"], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    )
    assert len(videos) == 2
    assert evaluate_predictions(videos.label, videos.score)["accuracy"] == 1.0


# B1: DCT mask correctness
@pytest.mark.parametrize("size", [8, 16, 32, 64])
def test_dct_masks_partition_and_exhaustive(size):
    """DCT masks must be mutually exclusive and exhaustive."""
    layer = FrequencyBands(low=0.12, high=0.35, method="dct")
    masks = layer.masks(size)
    assert masks.shape == (3, size, size)
    # Exhaustive: sum across bands = 1 everywhere
    assert torch.equal(masks.sum(0), torch.ones(size, size))
    # Mutually exclusive: no overlapping support
    assert (masks[0] * masks[1]).sum() == 0
    assert (masks[0] * masks[2]).sum() == 0
    assert (masks[1] * masks[2]).sum() == 0


@pytest.mark.parametrize("size", [8, 16, 32])
def test_dct_masks_dc_in_low_band(size):
    """DC component (0,0) must always be in low band."""
    layer = FrequencyBands(low=0.12, high=0.35, method="dct")
    masks = layer.masks(size)
    assert masks[0, 0, 0] == 1.0
    assert masks[1, 0, 0] == 0.0
    assert masks[2, 0, 0] == 0.0


def test_dct_mask_boundary_consistency():
    """Mask boundaries should be consistent with thresholds."""
    layer = FrequencyBands(low=0.1, high=0.5, method="dct")
    masks = layer.masks(100)
    # Count pixels in low band
    low_count = masks[0].sum().item()
    total = 100 * 100
    # Low band should be approximately pi * low^2 * total
    import math

    expected_low = math.pi * 0.1**2 * total / 2  # quarter circle area
    # Allow 20% tolerance due to discretization
    assert abs(low_count - expected_low) / expected_low < 0.2


# B2: FFT/DCT representation consistency
@pytest.mark.parametrize("method", ["dct", "fft"])
def test_frequency_output_is_frequency_domain(method):
    """Both DCT and FFT should return frequency-domain representations."""
    x = torch.rand(2, 3, 32, 32)
    layer = FrequencyBands(method=method)
    out = layer(x)
    assert out.shape == (2, 9, 32, 32)
    assert torch.isfinite(out).all()
    # Both should be real-valued
    assert not out.is_complex()


def test_fft_output_is_magnitude_non_negative():
    """FFT output should be magnitude (non-negative)."""
    x = torch.rand(2, 3, 32, 32)
    layer = FrequencyBands(method="fft")
    out = layer(x)
    assert (out >= 0).all()


def test_dct_output_can_be_negative():
    """DCT output should be real coefficients (can be negative)."""
    x = torch.rand(2, 3, 32, 32) * 2 - 1  # signed input
    layer = FrequencyBands(method="dct")
    out = layer(x)
    # With signed input, some coefficients should be negative
    assert (out < 0).any()


def test_srm_output_is_spatial_domain():
    """SRM output is spatial residuals (different representation, documented)."""
    x = torch.rand(2, 3, 32, 32)
    layer = FrequencyBands(method="srm")
    out = layer(x)
    assert out.shape == (2, 9, 32, 32)
    # SRM uses fixed 3x3 kernels, output is spatial
    assert torch.isfinite(out).all()


# B3: Gradient flow through dual-branch models
def test_dual_branch_gradient_flow_concat():
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    model = DeepfakeDetector("dual", pretrained=False, fusion="concat")
    logits = model(x)
    loss = logits.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # Check CNN parameters have gradients
    for p in model.frequency.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_dual_branch_gradient_flow_gated():
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    model = DeepfakeDetector("dual", pretrained=False, fusion="gated")
    logits = model(x)
    loss = logits.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    # Check frequency branch parameters have gradients
    for p in model.frequency.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    # Check gating parameters have gradients
    for p in model.gate.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    for p in model.frequency_projection.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_frequency_only_gradient_flow():
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    model = DeepfakeDetector("frequency", pretrained=False)
    logits = model(x)
    loss = logits.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_rgb_only_gradient_flow():
    x = torch.rand(2, 3, 224, 224, requires_grad=True)
    model = DeepfakeDetector("rgb", pretrained=False)
    logits = model(x)
    loss = logits.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


# B1/B2: Reconstruction property for DCT
def test_dct_masked_reconstruction():
    """Sum of masked DCT coefficients should equal original coefficients."""
    x = torch.rand(1, 3, 32, 32)
    layer = FrequencyBands(method="dct", selected_bands=("low", "mid", "high"))
    masks = layer.masks(32)
    # Actually compute DCT
    from src.models.frequency import dct_matrix

    basis_mat = dct_matrix(32, x.device, x.dtype)
    coeff = torch.matmul(torch.matmul(basis_mat, x), basis_mat.T)
    # Apply masks
    separated = coeff[:, None] * masks[None, :, None, :, :]
    # Sum across bands
    reconstructed_coeff = separated.sum(1)
    assert torch.allclose(reconstructed_coeff, coeff, atol=1e-5)
