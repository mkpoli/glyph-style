from collections import Counter
from pathlib import Path

from PIL import Image

from glyph_style.annotate import render_annotation_page, select_stratified
from glyph_style.schema import Sample


def test_select_stratified_balances_styles():
    samples = [
        *[Sample(id=f"s{i}", image=f"s{i}.png", style="seal", group_id="g1") for i in range(20)],
        *[Sample(id=f"r{i}", image=f"r{i}.png", style="regular", group_id="g2") for i in range(20)],
        *[Sample(id=f"c{i}", image=f"c{i}.png", style="cursive", group_id="g3") for i in range(20)],
    ]
    picked = select_stratified(samples, limit=12, seed=0)
    assert len(picked) == 12
    assert Counter(s.style for s in picked) == {"seal": 4, "regular": 4, "cursive": 4}


def test_render_quiz_page_chinese_buttons_blind_and_atlas_sync(tmp_path: Path):
    img_path = tmp_path / "crop.png"
    Image.new("RGB", (64, 64), color=(240, 235, 220)).save(img_path)
    html_out = render_annotation_page(
        [Sample(id="s1", image="crop.png", style="ming/old", group_id="doc1", character="𽀀", han="一")],
        tmp_path,
        embed_images=True,
        blind=True,
        atlas_url="https://glyphatlas.org",
    )
    assert "data:image/png;base64," in html_out
    assert "甲骨" in html_out and "金文" in html_out and "仿宋" in html_out and "宋明" in html_out
    assert "模糊" in html_out and "非漢字" in html_out and "跳過" in html_out
    assert "同步至 Glyph Atlas" in html_out
    assert '"style": "ming/old"' not in html_out
    assert "一" in html_out
