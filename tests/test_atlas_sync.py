from glyph_style.atlas_sync import build_atlas_batches
from glyph_style.schema import Sample


def test_build_atlas_batches_maps_and_chunks():
    samples = [
        *[Sample(id=f"r{i}", image="x.png", style="regular/woodblock", group_id="g1") for i in range(50)],
        Sample(id="f1", image="x.png", style="fangsong", group_id="g2"),
        Sample(id="o1", image="x.png", style="oracle", group_id="g3"),
        Sample(id="bad", image="x.png", style="illegible", group_id="g4"),
    ]
    plan = build_atlas_batches(samples, batch_size=48)
    assert plan.mapped_count == 51
    assert plan.skipped_count == 2
    assert plan.skipped_styles == {"illegible": 1, "oracle": 1}
    # 50 regular -> 2 batches (48 + 2), 1 fangsong -> 1 ming batch
    assert len(plan.batches) == 3
    by_style = {}
    for b in plan.batches:
        by_style.setdefault(b["style"], []).append(len(b["crops"]))
    assert by_style == {"ming": [1], "regular": [48, 2]}
