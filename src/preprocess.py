"""Image pair loading and two-point similarity alignment."""

from pathlib import Path

import cv2
import numpy as np

from .image_io import load_rgb_float


def load_image_pair(
    path_low: str | Path,
    path_high: str | Path,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an aligned pair and resize only if (width, height) is supplied."""
    low = load_rgb_float(path_low)
    high = load_rgb_float(path_high)
    if target_size is None:
        if low.shape != high.shape:
            raise ValueError("Image sizes differ; provide target_size explicitly.")
        return low, high

    width, height = target_size

    def resize(image: np.ndarray) -> np.ndarray:
        source_height, source_width = image.shape[:2]
        if (source_width, source_height) == (width, height):
            return image
        shrinking = width <= source_width and height <= source_height
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        return cv2.resize(image, (width, height), interpolation=interpolation)

    return resize(low), resize(high)


def align_by_two_points(
    img_moving: np.ndarray,
    pts_moving: list[tuple[float, float]],
    pts_ref: list[tuple[float, float]],
    output_size: tuple[int, int],
) -> np.ndarray:
    """Map two corresponding (x, y) landmarks by a similarity transform."""
    moving = np.asarray(pts_moving, dtype=np.float64)
    reference = np.asarray(pts_ref, dtype=np.float64)
    if moving.shape != (2, 2) or reference.shape != (2, 2):
        raise ValueError("Provide exactly two (x, y) points for each image.")

    sx, sy = moving[1] - moving[0]
    tx, ty = reference[1] - reference[0]
    source_norm_sq = sx * sx + sy * sy
    if source_norm_sq == 0 or (tx == 0 and ty == 0):
        raise ValueError("The two points in each image must be distinct.")

    real = (sx * tx + sy * ty) / source_norm_sq
    imag = (sx * ty - sy * tx) / source_norm_sq
    linear = np.array([[real, -imag], [imag, real]])
    offset = reference[0] - linear @ moving[0]
    matrix = np.column_stack((linear, offset))
    return _warp_similarity(img_moving, matrix, output_size)


def apply_similarity_misalignment(
    img: np.ndarray,
    pts: list[tuple[float, float]],
    dx: float = 12.0,
    dy: float = -8.0,
    angle_deg: float = 6.0,
    scale: float = 1.06,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Perturb the image and its landmarks with the same similarity matrix."""
    height, width = img.shape[:2]
    center = ((width - 1) / 2, (height - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, scale)
    matrix[:, 2] += (dx, dy)
    warped = _warp_similarity(img, matrix, (width, height))
    shifted = np.asarray(pts, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]
    return warped, [(float(x), float(y)) for x, y in shifted]


def _warp_similarity(
    image: np.ndarray, matrix: np.ndarray, output_size: tuple[int, int]
) -> np.ndarray:
    return cv2.warpAffine(
        image,
        matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
