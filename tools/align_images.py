"""Interactively align two photos using a pair of corresponding landmarks."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float, save_uint8_image
from src.preprocess import align_by_two_points


def pick_points(image: np.ndarray, label: str) -> list[tuple[float, float]]:
    height, width = image.shape[:2]
    scale = min(1.0, 1000 / width, 680 / height)
    preview_width = max(1, round(width * scale))
    preview_height = max(1, round(height * scale))
    preview = cv2.resize(image, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
    display = cv2.cvtColor(np.rint(preview * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    window = f"{label}: click 2 landmarks in order (Esc cancels)"
    points = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or len(points) == 2:
            return
        source_x = (x + 0.5) * width / preview_width - 0.5
        source_y = (y + 0.5) * height / preview_height - 0.5
        points.append((source_x, source_y))
        cv2.drawMarker(display, (x, y), (255, 255, 0), cv2.MARKER_CROSS, 13, 2)
        cv2.imshow(window, display)

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(window, display)
        cv2.setMouseCallback(window, on_mouse)
        while len(points) < 2:
            if cv2.waitKey(20) == 27:
                raise SystemExit("Alignment cancelled.")
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if visible < 1:
                raise SystemExit("Alignment cancelled.")
    finally:
        cv2.destroyAllWindows()

    return points


def resolve_photo(path: Path) -> Path:
    if path.parent == Path("."):
        return PROJECT_ROOT / "data" / "raw" / path
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align a moving photo to a reference using two mouse clicks per image."
    )
    parser.add_argument("reference", type=Path, help="Reference photo (bare names use data/raw/).")
    parser.add_argument("moving", type=Path, help="Moving photo (bare names use data/raw/).")
    parser.add_argument("-o", "--output", type=Path, help="Output PNG (default: data/aligned/).")
    args = parser.parse_args()

    reference = load_rgb_float(resolve_photo(args.reference))
    moving = load_rgb_float(resolve_photo(args.moving))
    print("Click the same two landmarks in the same order in both images.", flush=True)
    pts_ref = pick_points(reference, "Reference")
    pts_moving = pick_points(moving, "Moving")
    height, width = reference.shape[:2]
    aligned = align_by_two_points(moving, pts_moving, pts_ref, (width, height))

    output = args.output or PROJECT_ROOT / "data" / "aligned" / f"{args.moving.stem}_aligned.png"
    save_uint8_image(output, aligned)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
