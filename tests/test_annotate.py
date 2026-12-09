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


def test_render_annotation_page_blind_by_default_and_has_reject_labels(tmp_path: Path):
    img_path = tmp_path / "crop.png"
    Image.new("RGB", (64, 64), color=(240, 235, 220)).save(img_path)
    html_out = render_annotation_page(
        [Sample(id="s1", image="crop.png", style="ming/old", group_id="doc1", character="𽀀", han="一")],
        tmp_path,
        embed_images=True,
        blind=True,
    )
    assert "data:image/png;base64," in html_out
    assert "init:ming/old" not in html_out
    assert "illegible" in html_out
    assert "non_han" in html_out
    assert "Download JSONL" in html_out
    assert "一" in html_out
