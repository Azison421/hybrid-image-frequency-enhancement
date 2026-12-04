"""Objective image and boundary metrics for the hybrid experiments."""

from collections.abc import Callable, Sequence
from time import perf_counter

import numpy as np
from scipy.ndimage import sobel
from skimage.metrics import structural_similarity
from skimage.transform import rescale

from .filters import create_frequency_grid
from .image_io import rgb_to_gray_bt601


DEFAULT_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625)


def build_flat_mask(
    img_high: np.ndarray, border: int = 4, percentile: float = 25.0
) -> np.ndarray:
    """Select low-gradient pixels from the original high-frequency source."""
    gradient = _sobel_magnitude(rgb_to_gray_bt601(img_high))
    height, width = gradient.shape
    if border < 0 or 2 * border >= min(height, width):
        raise ValueError("The flat-mask border must leave a nonempty interior.")
    interior = np.s_[border:height - border, border:width - border]
    cutoff = np.percentile(gradient[interior], percentile)
    mask = np.zeros(gradient.shape, dtype=bool)
    mask[interior] = gradient[interior] <= cutoff
    return mask


def evaluate_hybrid(
    hybrid: np.ndarray,
    hybrid_raw: np.ndarray,
    img_low: np.ndarray,
    img_high: np.ndarray,
    high_raw: np.ndarray,
    flat_mask: np.ndarray,
    cutoff_low_ci: float,
    cutoff_high_ci: float,
    scales: Sequence[float] = DEFAULT_SCALES,
) -> dict:
    """Evaluate luma structure, edges, spectra and high-pass artifacts.

    The crossover is the first tie or sign change from largest to smallest
    scale, or None if there is no observed crossing. Undefined correlations
    and SSIM on images smaller than 3 px on either axis are NaN.
    For RGB fusion a pixel counts as clipped if any channel is out of range.
    """
    scales = list(scales)
    if not scales or not all(0 < scale <= 1 for scale in scales):
        raise ValueError("Provide at least one scale in (0, 1].")
    fused, source_low, source_high = map(rgb_to_gray_bt601, (hybrid, img_low, img_high))
    high = rgb_to_gray_bt601(high_raw)
    if flat_mask.dtype != bool or flat_mask.shape != high.shape or not flat_mask.any():
        raise ValueError("flat_mask must select pixels from the high-pass image.")

    ssim_low, ssim_high = [], []
    edge_corr_low, edge_corr_high = [], []
    for scale in scales:
        fused_s, low_s, high_s = (_at_scale(image, scale) for image in (fused, source_low, source_high))
        width = min(fused_s.shape)
        win_size = min(7, width if width % 2 else width - 1)
        ssim_low.append(_luma_ssim(fused_s, low_s, win_size))
        ssim_high.append(_luma_ssim(fused_s, high_s, win_size))

        fused_edges = _sobel_magnitude(fused_s)
        edge_corr_low.append(_pearson(fused_edges, _sobel_magnitude(low_s)))
        edge_corr_high.append(_pearson(fused_edges, _sobel_magnitude(high_s)))

    distance = create_frequency_grid(fused.shape, fused.shape)
    low_band = distance <= cutoff_low_ci
    high_band = distance >= cutoff_high_ci
    fused_spectrum = _log_spectrum(fused)
    low_spectrum = _log_spectrum(source_low)
    high_spectrum = _log_spectrum(source_high)

    variation_x = np.abs(np.diff(high, axis=1)).sum(dtype=np.float64)
    variation_y = np.abs(np.diff(high, axis=0)).sum(dtype=np.float64)
    clipped = (hybrid_raw < 0.0) | (hybrid_raw > 1.0)
    if clipped.ndim == 3:
        clipped = clipped.any(axis=2)

    return {
        "scales": scales,
        "ssim_low": ssim_low,
        "ssim_high": ssim_high,
        "edge_corr_low": edge_corr_low,
        "edge_corr_high": edge_corr_high,
        "crossover_scale": _crossover_scale(scales, np.subtract(edge_corr_high, edge_corr_low)),
        "low_band_spec_corr": _pearson(fused_spectrum[low_band], low_spectrum[low_band]),
        "high_band_spec_corr": _pearson(fused_spectrum[high_band], high_spectrum[high_band]),
        "flat_high_std": float(high[flat_mask].std(dtype=np.float64)),
        "high_tv": float((variation_x + variation_y) / high.size),
        "clip_ratio": float(clipped.mean() * 100.0),
    }


def measure_gibbs_overshoot_pct(
    high_raw: np.ndarray,
    step_row: int = 256,
    step_col: int = 256,
    step_height: float = (224 - 48) / 255.0,
) -> float:
    """Return the larger opposite-sign lobe as a percentage of the step.

    The bright half is searched for negative values and the dark half for
    positive values across the entire scan line of the signed high-pass data.
    """
    luma = rgb_to_gray_bt601(high_raw)
    height, width = luma.shape
    if not 0 <= step_row < height or not 0 < step_col < width or step_height <= 0:
        raise ValueError("The scan line and step must lie inside the image with a positive step height.")
    profile = luma[step_row]
    dark_rebound = float(profile[:step_col].max())
    bright_rebound = -float(profile[step_col:].min())
    return 100.0 * max(0.0, dark_rebound, bright_rebound) / step_height


def measure_padding_border_metrics(
    img_low: np.ndarray,
    low_img: np.ndarray,
    high_raw: np.ndarray,
    hybrid: np.ndarray,
    reflect_hybrid: np.ndarray,
    border: int = 8,
) -> dict[str, float]:
    """Measure BT.601 luma statistics over the outer image ring."""
    height, width = hybrid.shape[:2]
    if border < 1:
        raise ValueError("The border must be at least one pixel wide.")
    ring = np.ones((height, width), dtype=bool)
    ring[border:height - border, border:width - border] = False

    source_mean = rgb_to_gray_bt601(img_low)[ring].mean(dtype=np.float64)
    low_mean = rgb_to_gray_bt601(low_img)[ring].mean(dtype=np.float64)
    high_abs = np.abs(rgb_to_gray_bt601(high_raw)[ring])
    hybrid_luma = rgb_to_gray_bt601(hybrid)[ring]
    reflect_luma = rgb_to_gray_bt601(reflect_hybrid)[ring]
    return {
        "border_low_mean": float(low_mean),
        "border_low_drop": float(source_mean - low_mean),
        "border_high_abs_mean": float(high_abs.mean(dtype=np.float64)),
        "border_mae_vs_reflect": float(np.abs(hybrid_luma - reflect_luma).mean(dtype=np.float64)),
    }


def measure_runtime_ms(
    fn: Callable[[], object], warmup: int = 3, repeats: int = 20
) -> tuple[float, float]:
    """Return the mean and population standard deviation of warm runtimes."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive.")
    for _ in range(warmup):
        fn()

    samples = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        start = perf_counter()
        fn()
        samples[i] = (perf_counter() - start) * 1000.0
    return float(samples.mean()), float(samples.std())


def _at_scale(image: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return image
    return rescale(image, scale, anti_aliasing=True, preserve_range=True)


def _luma_ssim(image: np.ndarray, source: np.ndarray, win_size: int) -> float:
    if win_size < 3:
        return float("nan")
    return float(structural_similarity(image, source, data_range=1.0, win_size=win_size))


def _sobel_magnitude(image: np.ndarray) -> np.ndarray:
    return np.hypot(sobel(image, axis=0), sobel(image, axis=1))


def _log_spectrum(image: np.ndarray) -> np.ndarray:
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    if first.size < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(np.corrcoef(first.ravel(), second.ravel())[0, 1])


def _crossover_scale(scales: Sequence[float], differences: np.ndarray) -> float | None:
    indices = np.argsort(scales)[::-1]
    sorted_scales = np.asarray(scales)[indices]
    differences = differences[indices]
    for i, (scale, difference) in enumerate(zip(sorted_scales, differences, strict=True)):
        if difference == 0:
            return float(scale)
        if i > 0 and differences[i - 1] * difference < 0:
            previous = differences[i - 1]
            fraction = previous / (previous - difference)
            start, end = np.log2(sorted_scales[i - 1:i + 1])
            return float(np.exp2(start + fraction * (end - start)))
    return None
