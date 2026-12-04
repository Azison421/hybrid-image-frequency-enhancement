"""Extract the two course pairs and generate the synthetic benchmark."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PPTX_PATH = PROJECT_ROOT / "DIP-Exp03-04 频域图像增强-混合图像-上机.pptx"
DATA_DIR = PROJECT_ROOT / "data"


def read_panel(deck: ZipFile, name: str, expected_size: tuple[int, int]) -> Image.Image:
    with Image.open(BytesIO(deck.read(f"ppt/media/{name}"))) as embedded:
        if embedded.size != expected_size:
            raise ValueError(f"Unexpected size for {name}: {embedded.size}")
        return embedded.convert("RGB")


def crop_elephant_leopard(panel: Image.Image) -> dict[str, Image.Image]:
    # Slide 8 has overlaid arrows and text, so use the known panel bounds.
    # Each inset starts 2 px inside the frame. An extra pixel on the wider
    # reference frames is discarded on the right to keep the sizes identical.
    frames = {
        "low_elephant.png": (4, 4),
        "high_leopard.png": (4, 270),
        "ref_low_elephant.png": (462, 4),
        "ref_high_leopard.png": (462, 270),
    }
    crops = {
        name: panel.crop((left + 2, top + 2, left + 292, top + 212))
        for name, (left, top) in frames.items()
    }
    crops["ref_hybrid.png"] = panel.crop((838, 2, 1556, 480))
    return crops


def crop_dog_cat(panel: Image.Image) -> dict[str, Image.Image]:
    # Source row 3 retains a bright fringe; row 191 is clean. Shifting the
    # planned vertical window by one pixel keeps every crop 188 px high.
    top, bottom = 4, 192
    pixels = np.asarray(panel)[top:bottom]
    white = np.all(pixels >= 245, axis=2)
    white_columns = white.mean(axis=0) >= 0.99
    transitions = np.flatnonzero(np.diff(np.r_[False, white_columns, False]))
    if len(transitions) != 4:
        raise ValueError("Expected exactly two white separators in image6.png.")
    first_start, first_end, second_start, second_end = transitions

    names = ("low_dog.png", "ref_hybrid.png", "high_cat.png")
    panels = ((0, first_start), (first_end, second_start), (second_end, panel.width))
    crops = {}
    for name, (panel_left, panel_right) in zip(names, panels, strict=True):
        right = int(panel_right) - 2
        left = right - 212
        if left < panel_left + 2:
            raise ValueError(f"Panel is too narrow for the 212 px inset: {name}")
        crops[name] = panel.crop((left, top, right, bottom))
    return crops


def make_synthetic_bench() -> dict[str, Image.Image]:
    size = 512
    center = (size - 1) / 2
    y, x = np.ogrid[:size, :size]
    radius = np.hypot((x - center) / 180, (y - center) / 158)
    weight = 0.5 * (1.0 + np.cos(np.pi * np.minimum(radius, 1.0)))
    background = np.array([194, 204, 214])
    warm = np.array([240, 140, 66])
    low = np.rint(background + weight[..., None] * (warm - background)).astype(np.uint8)

    # The entire center row contains exactly one transition, at x = 256.
    high = np.full((size, size), 48, dtype=np.uint8)
    high[144:368, 256:] = 224

    rng = np.random.default_rng(2026)
    phase_sine, phase_square = rng.uniform(0, 2 * np.pi, size=2)
    columns = np.arange(144)
    sinusoid = np.sin(2 * np.pi * columns / 16 + phase_sine)
    square_wave = np.sin(2 * np.pi * columns / 8 + phase_square)
    high[40:104, 320:464] = np.rint(128 + 100 * sinusoid).astype(np.uint8)
    high[408:472, 48:192] = np.where(square_wave >= 0, 232, 24).astype(np.uint8)

    high_image = Image.fromarray(high)
    draw = ImageDraw.Draw(high_image)
    draw.rectangle((44, 36, 176, 108), outline=233, width=3)
    draw.line((45, 106, 174, 38), fill=204, width=3)
    draw.ellipse((332, 398, 462, 478), outline=240, width=3)
    return {
        "low_synth.png": Image.fromarray(low),
        "high_synth.png": high_image.convert("RGB"),
    }


def save_and_report(folder: Path, images: dict[str, Image.Image]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        path = folder / name
        image.save(path, format="PNG")

        pixels = np.asarray(image)
        gray = pixels @ np.array([0.299, 0.587, 0.114])
        print(
            f"{path.relative_to(PROJECT_ROOT).as_posix()} {image.width}x{image.height} RGB "
            f"min={pixels.min()} max={pixels.max()} mean={pixels.mean():.2f} "
            f"edges 1px (top/bottom/left/right): {gray[0].mean():.2f}/"
            f"{gray[-1].mean():.2f}/{gray[:, 0].mean():.2f}/{gray[:, -1].mean():.2f}"
        )


def main() -> None:
    with ZipFile(PPTX_PATH, mode="r") as deck:
        elephant_panel = read_panel(deck, "image10.png", (1562, 486))
        dog_panel = read_panel(deck, "image6.png", (668, 194))

    print("Pixel statistics in 0-255; edge means use BT.601 luma.")
    save_and_report(DATA_DIR / "course_pairs" / "elephant_leopard", crop_elephant_leopard(elephant_panel))
    save_and_report(DATA_DIR / "course_pairs" / "dog_cat", crop_dog_cat(dog_panel))
    save_and_report(DATA_DIR / "synthetic_bench", make_synthetic_bench())
    (DATA_DIR / "raw").mkdir(exist_ok=True)
    (DATA_DIR / "aligned").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
