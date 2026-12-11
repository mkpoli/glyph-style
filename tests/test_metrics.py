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


def test_evaluate_set_accuracy_and_adjacent_vs_far_errors():
    samples = [
        Sample(id="1", image="1.png", style="running", style_alt="cursive", group_id="g1", split="test"),
        Sample(id="2", image="2.png", style="regular", group_id="g1", split="test"),
        Sample(id="3", image="3.png", style="seal", group_id="g2", split="test"),
    ]
    preds = [
        Prediction(id="1", style="cursive"),  # matches style_alt -> set hit
        Prediction(id="2", style="running"),  # adjacent error
        Prediction(id="3", style="cursive"),  # far error
    ]
    report = evaluate(samples, preds, split="test")
    assert report["strict_accuracy"] == 0.0
    assert report["set_accuracy"] == round(1 / 3, 4)
    assert report["adjacent_error_rate"] == round(1 / 3, 4)
    assert report["far_error_rate"] == round(1 / 3, 4)
