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


def test_validate_manifest_accepts_clean_manifest(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    (tmp_path / "a1.png").write_bytes(b"fake")
    (tmp_path / "b1.png").write_bytes(b"fake")
    write_manifest(
        manifest,
        [
            Sample(id="a1", image="a1.png", style="ming/fangsong", group_id="doc1", split="train"),
            Sample(id="b1", image="b1.png", style="regular/woodblock", group_id="doc2", split="test"),
        ],
    )
    assert validate_manifest(manifest, check_images=True) == []
