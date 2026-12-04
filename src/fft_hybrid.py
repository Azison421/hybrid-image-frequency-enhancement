"""Signed FFT filtering and hybrid image composition."""

import numpy as np

from .filters import build_filter
from .image_io import rgb_to_gray_bt601


def frequency_filter_2d(
    channel: np.ndarray,
    filter_type: str,
    mode: str,
    cutoff_ci: float,
    order: int = 2,
    padding_mode: str = "reflect",
) -> dict[str, np.ndarray]:
    """Filter one channel and return its cropped image and centered spectra."""
    if channel.ndim != 2:
        raise ValueError("frequency_filter_2d expects a single (H, W) channel.")
    return _filter_image(channel, filter_type, mode, cutoff_ci, order, padding_mode)


def generate_hybrid_fft(
    img_low: np.ndarray,
    img_high: np.ndarray,
    filter_type: str = "gaussian",
    cutoff_low_ci: float = 10.0,
    cutoff_high_ci: float = 18.0,
    order: int = 2,
    color_mode: str = "color_gray",
    alpha: float = 1.0,
    beta: float = 1.0,
    padding_mode: str = "reflect",
) -> dict:
    """Combine the filtered branches and return per-branch spectrum data.

    ``low_spectrum`` and ``high_spectrum`` contain the centered input and
    output log magnitude spectra and mask. RGB spectra represent green.
    """
    low_source, high_source = _prepare_branches(img_low, img_high, color_mode)
    low = _filter_image(low_source, filter_type, "lowpass", cutoff_low_ci, order, padding_mode)
    high = _filter_image(high_source, filter_type, "highpass", cutoff_high_ci, order, padding_mode)
    fused = _combine_branches(low.pop("spatial"), high.pop("spatial"), alpha, beta)
    return {**fused, "low_spectrum": low, "high_spectrum": high}


def _filter_image(
    image: np.ndarray,
    filter_type: str,
    mode: str,
    cutoff_ci: float,
    order: int,
    padding_mode: str,
) -> dict[str, np.ndarray]:
    height, width = image.shape[:2]
    channel_pad = ((0, 0),) if image.ndim == 3 else ()
    top = left = 0
    if padding_mode == "reflect":
        top, left = height // 2, width // 2
        padding = ((top, height - top), (left, width - left))
        padded = np.pad(image, padding + channel_pad, mode="reflect")
    elif padding_mode == "zero":
        padding = ((0, height), (0, width))
        padded = np.pad(image, padding + channel_pad, mode="constant")
    elif padding_mode == "none":
        padded = image
    else:
        raise ValueError(f"Unknown FFT padding mode: {padding_mode}")

    axes = (0, 1)
    spectrum = np.fft.fftshift(np.fft.fft2(padded, axes=axes), axes=axes)
    mask = build_filter(padded.shape[:2], (height, width), filter_type, mode, cutoff_ci, order)
    filtered = spectrum * (mask[..., None] if image.ndim == 3 else mask)
    inverse = np.fft.ifft2(np.fft.ifftshift(filtered, axes=axes), axes=axes).real
    spatial = inverse[top:top + height, left:left + width].astype(np.float32)

    if image.ndim == 3:
        spectrum = spectrum[..., 1]
        filtered = filtered[..., 1]
    return {
        "spatial": spatial,
        "spectrum_in": np.log1p(np.abs(spectrum)).astype(np.float32),
        "mask": mask,
        "spectrum_out": np.log1p(np.abs(filtered)).astype(np.float32),
    }


def _prepare_branches(
    img_low: np.ndarray, img_high: np.ndarray, color_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    if color_mode not in ("gray_gray", "color_gray", "color_color", "gray_color"):
        raise ValueError(f"Unknown color mode: {color_mode}")
    low_mode, high_mode = color_mode.split("_")
    low = _select_channels(img_low, low_mode)
    high = _select_channels(img_high, high_mode)
    if low.shape[:2] != high.shape[:2]:
        raise ValueError("The two images must have matching spatial dimensions.")
    return low, high


def _select_channels(image: np.ndarray, mode: str) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3):
        raise ValueError("Expected a grayscale (H, W) or RGB (H, W, 3) image.")
    if mode == "gray":
        return rgb_to_gray_bt601(image)
    if image.ndim == 2:
        return np.repeat(image[..., None], 3, axis=2)
    return image


def _combine_branches(
    low_img: np.ndarray, high_raw: np.ndarray, alpha: float, beta: float
) -> dict[str, np.ndarray]:
    low = low_img[..., None] if low_img.ndim < high_raw.ndim else low_img
    high = high_raw[..., None] if high_raw.ndim < low_img.ndim else high_raw
    hybrid_raw = np.float32(alpha) * low + np.float32(beta) * high
    return {
        "hybrid": np.clip(hybrid_raw, 0.0, 1.0),
        "hybrid_raw": hybrid_raw,
        "low_img": low_img,
        "high_raw": high_raw,
        "high_vis": np.clip(high_raw + 0.5, 0.0, 1.0),
    }
