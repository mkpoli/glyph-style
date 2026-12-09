"""Image preparation shared by training, evaluation, and inference.

Ported from `glyph_atlas.style_teacher`. Supports both:
- `binarise` mode: Otsu thresholding, polarity normalisation (for rubbings), speck removal,
  ink-tight cropping with margin, and square padding.
- `grayscale` mode: preserves paper/ink tone while still normalising to a centred square,
  useful for distinguishing subtle print textures (e.g. woodblock vs. movable type).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

#: Default ImageNet normalisation used by timm ConvNeXt backbones.
MEAN = 0.485
STD = 0.229
SIZE = 128
#: The ink box grows by this share of its longer side on every edge.
MARGIN = 0.08
#: An ink component smaller than this share of the largest one is treated as a speck.
SPECK = 0.01


def otsu(values: np.ndarray) -> int:
    """Return the grey level that best separates the histogram of `values` into two classes."""
    histogram = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    weight = np.cumsum(histogram)
    mean = np.cumsum(histogram * np.arange(256))
    total, total_mean = weight[-1], mean[-1]
    background = total - weight
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (total_mean * weight - mean * total) ** 2 / (weight * background)
    return int(np.nanargmax(np.where(np.isfinite(between), between, np.nan)))


def flatten(image: Image.Image) -> Image.Image:
    """Convert `image` to 8-bit greyscale, compositing any alpha channel onto white paper."""
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(paper, rgba).convert("L")
    return image.convert("L")


def binarise(image: Image.Image) -> np.ndarray:
    """Return a boolean ink mask of `image` (True where ink is present).

    Paper is inferred from the border majority, so rubbings (light ink on dark stone)
    are inverted while bold characters on tight crops keep their polarity.
    """
    grey = np.asarray(flatten(image), dtype=np.uint8)
    if grey.max() == grey.min():
        return np.zeros(grey.shape, dtype=bool)
    dark = grey <= otsu(grey)
    border = np.concatenate([dark[0], dark[-1], dark[1:-1, 0], dark[1:-1, -1]])
    return ~dark if border.mean() > 0.5 else dark


def despeck(ink: np.ndarray, *, speck_ratio: float = SPECK) -> np.ndarray:
    """Remove connected ink components smaller than `speck_ratio` of the largest component."""
    from scipy import ndimage

    labels, count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    if count < 2:
        return ink
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= speck_ratio * sizes.max()) + 1
    return np.isin(labels, keep)


def prepare(
    image: Image.Image,
    *,
    size: int = SIZE,
    mode: str = "binarise",
    margin: float = MARGIN,
) -> Image.Image:
    """Prepare a character crop as a `(size, size)` 8-bit greyscale square.

    Args:
        image: Input PIL image.
        size: Output square edge length in pixels.
        mode: ``"binarise"`` (Otsu + despeck + tight ink crop) or ``"grayscale"`` (pad to square).
        margin: Margin share added around the tight ink bounding box in ``"binarise"`` mode.
    """
    if mode == "grayscale":
        grey = flatten(image)
        side = max(grey.size)
        canvas = Image.new("L", (side, side), color=255)
        canvas.paste(grey, ((side - grey.width) // 2, (side - grey.height) // 2))
        return canvas.resize((size, size), Image.Resampling.BILINEAR)
    if mode != "binarise":
        raise ValueError(f"unsupported prepare mode: {mode!r}")

    ink = despeck(binarise(image))
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(rows):
        top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
        ink = ink[top:bottom, left:right]
    height, width = ink.shape
    side = int(max(height, width) * (1 + 2 * margin)) + 1
    canvas = np.full((side, side), 255, dtype=np.uint8)
    y, x = (side - height) // 2, (side - width) // 2
    canvas[y : y + height, x : x + width][ink] = 0
    return Image.fromarray(canvas, mode="L").resize((size, size), Image.Resampling.BILINEAR)


def tensor(image: Image.Image, *, mean: float = MEAN, std: float = STD) -> np.ndarray:
    """Convert a prepared greyscale square to a `(3, H, W)` float32 NCHW-ready array."""
    array = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    array = (array - np.float32(mean)) / np.float32(std)
    return np.ascontiguousarray(np.repeat(array[None], 3, axis=0))
