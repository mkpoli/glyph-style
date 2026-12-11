import numpy as np
from PIL import Image

from glyph_style.preprocess import SIZE, binarise, prepare, tensor


def _synthetic_glyph(*, invert: bool = False) -> Image.Image:
    arr = np.full((64, 48), 255, dtype=np.uint8)
    arr[16:48, 20:28] = 10
    arr[28:36, 10:38] = 10
    if invert:
        arr = 255 - arr
    return Image.fromarray(arr, mode="L")


def test_binarise_handles_rubbing_polarity():
    normal = binarise(_synthetic_glyph(invert=False))
    rubbing = binarise(_synthetic_glyph(invert=True))
    assert np.array_equal(normal, rubbing)
    assert normal.sum() > 0


def test_prepare_binarise_and_grayscale_shapes():
    img = _synthetic_glyph()
    out_bin = prepare(img, size=SIZE, mode="binarise")
    out_gray = prepare(img, size=64, mode="grayscale")
    out_dual = prepare(img, size=SIZE, mode="dual")
    assert out_bin.size == (SIZE, SIZE)
    assert out_gray.size == (64, 64)
    assert out_dual.size == (SIZE, SIZE)
    assert out_dual.mode == "RGB"
    t = tensor(out_bin)
    t_dual = tensor(out_dual)
    assert t.shape == (3, SIZE, SIZE)
    assert t_dual.shape == (3, SIZE, SIZE)
    assert t.dtype == np.float32
    assert t_dual.dtype == np.float32
