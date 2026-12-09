from pathlib import Path

from PIL import Image

from glyph_style.annotate import render_annotation_page
from glyph_style.schema import Sample


def test_render_annotation_page_embeds_images_and_subtypes(tmp_path: Path):
    img_path = tmp_path / "crop.png"
    Image.new("L", (32, 32), color=240).save(img_path)
    html_out = render_annotation_page(
        [Sample(id="s1", image="crop.png", style="ming/old", group_id="doc1", character="漢")],
        tmp_path,
        embed_images=True,
    )
    assert "data:image/png;base64," in html_out
    assert "ming/fangsong" in html_out
    assert "regular/woodblock" in html_out
    assert "漢" in html_out
