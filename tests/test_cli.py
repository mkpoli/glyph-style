import json
from pathlib import Path

from typer.testing import CliRunner

from glyph_style.cli import app
from glyph_style.schema import Prediction, Sample, write_manifest, write_predictions

runner = CliRunner()


def test_cli_taxonomy_json():
    res = runner.invoke(app, ["taxonomy", "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    coarse_ids = [c["id"] for c in payload["coarse"]]
    assert "oracle" in coarse_ids
    assert "bronze" in coarse_ids
    assert "fangsong" in coarse_ids
    assert "non_han" in payload["auxiliary"]


def test_cli_validate_and_eval(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    preds = tmp_path / "preds.jsonl"
    write_manifest(
        manifest,
        [
            Sample(id="1", image="1.png", style="seal", group_id="g1", corpus="c1", split="test"),
            Sample(id="2", image="2.png", style="cursive", group_id="g2", corpus="c2", split="test"),
        ],
    )
    write_predictions(
        preds,
        [
            Prediction(id="1", style="seal"),
            Prediction(id="2", style="running"),
        ],
    )
    val_res = runner.invoke(app, ["validate", str(manifest)])
    assert val_res.exit_code == 0

    eval_res = runner.invoke(app, ["eval", str(manifest), str(preds), "--split", "test"])
    assert eval_res.exit_code == 0
    report = json.loads(eval_res.stdout)
    assert report["coarse"]["accuracy"] == 0.5
    assert report["group_macro_accuracy"] == 0.5
