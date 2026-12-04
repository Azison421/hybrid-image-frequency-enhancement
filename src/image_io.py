"""Read and write normalized RGB images on paths containing Unicode."""

from pathlib import Path

import cv2
import numpy as np


def load_rgb_float(path: str | Path) -> np.ndarray:
    """Read an image as RGB float32 in [0, 1]."""
    path = Path(path)
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Empty image file: {path}")
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def save_uint8_image(path: str | Path, img: np.ndarray) -> None:
    """Clip normalized RGB or grayscale image data and save an 8-bit PNG."""
    path = Path(path)
    pixels = np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    elif pixels.ndim != 2:
        raise ValueError("Expected a grayscale (H, W) or RGB (H, W, 3) image.")
    success, encoded = cv2.imencode(".png", pixels)
    if not success:
        raise OSError(f"Cannot encode PNG: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def rgb_to_gray_bt601(img: np.ndarray) -> np.ndarray:
    """Compute BT.601 luma from RGB, or cast grayscale input to float32."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return img
    red, green, blue = img[..., 0], img[..., 1], img[..., 2]
    return 0.299 * red + 0.587 * green + 0.114 * blue
