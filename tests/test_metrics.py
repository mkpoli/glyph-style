from glyph_style.metrics import evaluate
from glyph_style.schema import Prediction, Sample


def test_evaluate_coarse_fine_corpus_and_group_macro():
    samples = [
        Sample(id="1", image="1.png", style="ming/old", group_id="g1", corpus="c1", split="test"),
        Sample(id="2", image="2.png", style="ming/modern", group_id="g1", corpus="c1", split="test"),
        Sample(id="3", image="3.png", style="regular/woodblock", group_id="g2", corpus="c2", split="test"),
    ]
    preds = [
        Prediction(id="1", style="ming/old"),
        Prediction(id="2", style="ming"),
        Prediction(id="3", style="regular/woodblock"),
    ]
    report = evaluate(samples, preds, split="test")
    assert report["evaluated"] == 3
    assert report["missing_predictions"] == 0
    assert report["coarse"]["accuracy"] == 1.0
    assert report["group_macro_accuracy"] == 1.0
    assert report["per_corpus"]["c1"]["accuracy"] == 1.0
    assert report["per_corpus"]["c2"]["accuracy"] == 1.0
    assert report["fine"] is not None
    assert report["fine"]["coarse_only_predictions"] == 1
    assert report["fine"]["accuracy"] == round(2 / 3, 4)


def test_evaluate_counts_missing_predictions_as_errors():
    samples = [
        Sample(id="1", image="1.png", style="seal", group_id="g1", corpus="c1", split="test"),
        Sample(id="2", image="2.png", style="cursive", group_id="g2", corpus="c2", split="test"),
    ]
    preds = [Prediction(id="1", style="seal")]
    report = evaluate(samples, preds, split="test")
    assert report["evaluated"] == 2
    assert report["missing_predictions"] == 1
    assert report["coarse"]["accuracy"] == 0.5
    assert report["group_macro_accuracy"] == 0.5
    assert report["per_corpus"]["c2"]["accuracy"] == 0.0
