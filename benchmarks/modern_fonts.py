"""Render Han glyphs from the open-licence typefaces listed in `modern-fonts.json`.

The files come from https://github.com/google/fonts and are kept in `cache/fonts/google`.
Faces outside the classifier's styles carry the label `display`.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageFont

from build_open_fonts import HAN_CHARS, render_glyph

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "cache/fonts/google"
RAW = "https://raw.githubusercontent.com/google/fonts/main/"


def font_file(face: dict) -> Path:
    """Local path of a face, downloaded on first use."""
    path = CACHE / Path(face["path"]).name
    if not path.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(RAW + urllib.parse.quote(face["path"]), part)
        part.rename(path)
    return path


def modern_font_items(per_font: int) -> list[dict]:
    """One item per face and character, limited to characters the face maps."""
    from fontTools.ttLib import TTFont

    items = []
    for face in json.loads((ROOT / "modern-fonts.json").read_text(encoding="utf-8")):
        path = font_file(face)
        with TTFont(path, lazy=True) as ttf:
            mapped = set(ttf.getBestCmap())
        chars = [c for c in dict.fromkeys(HAN_CHARS) if ord(c) in mapped][:per_font]
        for char in chars:
            items.append(
                {
                    "kind": "font",
                    "font_path": str(path),
                    "weight": face.get("weight"),
                    "char": char,
                    "style": face["style"],
                    "group_id": face["id"],
                    "source": f"google-fonts/{face['family']}",
                    "han": f"U+{ord(char):04X}",
                    "split": "font",
                }
            )
    return items


_loaded: dict[tuple[str, int | None], ImageFont.FreeTypeFont] = {}


def render_item(item: dict) -> Image.Image:
    key = (item["font_path"], item["weight"])
    if key not in _loaded:
        font = ImageFont.truetype(item["font_path"], size=112)
        if item["weight"]:
            font.set_variation_by_axes([item["weight"]])
        _loaded[key] = font
    image = render_glyph(_loaded[key], item["char"])
    return image if image is not None else Image.new("L", (160, 160), 255)
