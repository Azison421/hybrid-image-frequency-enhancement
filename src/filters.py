"""Isotropic frequency coordinates and radial transfer functions."""

import numpy as np


def create_frequency_grid(
    padded_shape: tuple[int, int], orig_shape: tuple[int, int]
) -> np.ndarray:
    """Return centered radial distances in cycles per original short side."""
    rows, cols = padded_shape
    fy = np.fft.fftshift(np.fft.fftfreq(rows))
    fx = np.fft.fftshift(np.fft.fftfreq(cols))
    distance = min(orig_shape) * np.hypot(fy[:, None], fx[None, :])
    return distance.astype(np.float32)


def build_filter(
    padded_shape: tuple[int, int],
    orig_shape: tuple[int, int],
    filter_type: str,
    mode: str,
    cutoff_ci: float,
    order: int = 2,
) -> np.ndarray:
    """Build a centered float32 transfer mask with its gain in [0, 1]."""
    distance = create_frequency_grid(padded_shape, orig_shape)
    mask = radial_transfer_profile(distance, filter_type, mode, cutoff_ci, order)
    if mode == "highpass":
        rows, cols = padded_shape
        mask[rows // 2, cols // 2] = 0.0
    return mask


def radial_transfer_profile(
    d_grid: np.ndarray,
    filter_type: str,
    mode: str,
    cutoff_ci: float,
    order: int = 2,
) -> np.ndarray:
    """Evaluate the same radial formula used by the 2D mask."""
    if mode not in ("lowpass", "highpass"):
        raise ValueError(f"Unknown frequency filter mode: {mode}")
    if not np.isfinite(cutoff_ci) or cutoff_ci <= 0:
        raise ValueError("cutoff_ci must be positive and finite.")

    distance = np.asarray(d_grid, dtype=np.float64)
    lowpass = mode == "lowpass"
    if filter_type == "ideal":
        gain = distance <= cutoff_ci if lowpass else distance > cutoff_ci
    elif filter_type == "butterworth":
        if order < 1:
            raise ValueError("Butterworth order must be at least 1.")
        ratio = distance / cutoff_ci if lowpass else cutoff_ci / (distance + 1e-8)
        with np.errstate(over="ignore"):
            gain = 1.0 / (1.0 + ratio ** (2 * order))
        if not lowpass:
            gain = np.where(distance == 0, 0.0, gain)
    elif filter_type == "gaussian":
        exponent = -0.5 * (distance / cutoff_ci) ** 2
        gain = np.exp(exponent) if lowpass else -np.expm1(exponent)
    else:
        raise ValueError(f"Unknown frequency filter: {filter_type}")
    return gain.astype(np.float32)
