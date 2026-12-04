"""Hybrid image fusion from 2D wavelet subbands."""

import numpy as np
import pywt

from .fft_hybrid import _combine_branches, _prepare_branches


def generate_hybrid_dwt(
    img_low: np.ndarray,
    img_high: np.ndarray,
    wavelet: str = "bior4.4",
    level: int = 3,
    subband_mode: str = "gap",
    color_mode: str = "color_gray",
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict[str, np.ndarray]:
    """Reconstruct the low approximation and the selected high details.

    The ``gap`` mode zeros only the coarsest details (level L), adjacent to
    the level-L approximation. ``all`` keeps every detail level.
    """
    if subband_mode not in ("gap", "all"):
        raise ValueError(f"Unknown DWT subband mode: {subband_mode}")
    if level < 1:
        raise ValueError("DWT level must be at least 1.")

    low_source, high_source = _prepare_branches(img_low, img_high, color_mode)
    height, width = low_source.shape[:2]
    axes = (0, 1)
    low_coeffs = pywt.wavedec2(low_source, wavelet, "symmetric", level=level, axes=axes)
    high_coeffs = pywt.wavedec2(high_source, wavelet, "symmetric", level=level, axes=axes)

    zeroed_low_details = [
        tuple(np.zeros_like(band) for band in details) for details in low_coeffs[1:]
    ]
    low_bands = [low_coeffs[0], *zeroed_low_details]
    high_bands = [np.zeros_like(high_coeffs[0]), *high_coeffs[1:]]
    if subband_mode == "gap":
        high_bands[1] = tuple(np.zeros_like(band) for band in high_coeffs[1])

    low_img = pywt.waverec2(low_bands, wavelet, "symmetric", axes=axes)[:height, :width]
    high_raw = pywt.waverec2(high_bands, wavelet, "symmetric", axes=axes)[:height, :width]
    return _combine_branches(low_img, high_raw, alpha, beta)
