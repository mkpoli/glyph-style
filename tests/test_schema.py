from pathlib import Path

from glyph_style.schema import Sample, validate_manifest, write_manifest


def test_validate_manifest_catches_group_leakage(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(
        manifest,
        [
            Sample(id="a1", image="a1.png", style="ming/old", group_id="doc1", split="train"),
            Sample(id="a2", image="a2.png", style="ming/old", group_id="doc1", split="test"),
        ],
    )
    errors = validate_manifest(manifest)
    assert any("group leakage" in err for err in errors)


def test_validate_manifest_checks_rendition_and_images(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    (tmp_path / "a1.png").write_bytes(b"fake")
    (tmp_path / "b1.png").write_bytes(b"fake")
    write_manifest(
        manifest,
        [
            Sample(
                id="a1",
                image="a1.png",
                style="fangsong",
                group_id="doc1",
                rendition="scan",
                split="train",
            ),
            Sample(
                id="b1",
                image="b1.png",
                style="regular/woodblock",
                group_id="doc2",
                rendition="rubbing",
                split="test",
            ),
        ],
    )
    assert validate_manifest(manifest, check_images=True) == []

    bad = tmp_path / "bad.jsonl"
    write_manifest(
        bad,
        [
            Sample(id="x1", image="a1.png", style="oracle", group_id="g1", rendition="bogus"),
            Sample(id="x2", image="a1.png", style="fangsong", group_id="g2", production="printed/woodblock"),
            Sample(id="x3", image="a1.png", style="seal", style_alt="cursive", group_id="g3"),
        ],
    )
    errors = validate_manifest(bad)
    assert any("invalid rendition" in err for err in errors)
    assert any("not allowed with production" in err for err in errors)
    assert any("not adjacent" in err for err in errors)
