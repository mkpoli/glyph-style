from glyph_style.metrics import evaluate
from glyph_style.schema import Prediction, Sample


def test_evaluate_coarse_and_fine_and_groups():
    samples = [
        Sample(id="1", image="1.png", style="ming/old", group_id="g1", split="test"),
        Sample(id="2", image="2.png", style="ming/fangsong", group_id="g1", split="test"),
        Sample(id="3", image="3.png", style="regular/woodblock", group_id="g2", split="test"),
    ]
    preds = [
        Prediction(id="1", style="ming/old"),
        Prediction(id="2", style="ming/modern"),
        Prediction(id="3", style="regular/woodblock"),
    ]
    report = evaluate(samples, preds, split="test")
    assert report["evaluated"] == 3
    assert report["coarse"]["accuracy"] == 1.0
    assert report["fine"] is not None
    assert report["fine"]["accuracy"] == round(2 / 3, 4)
    assert report["per_group"]["g1"]["accuracy"] == 1.0
    assert report["per_group"]["g2"]["accuracy"] == 1.0
