"""Manifest and prediction JSONL schemas and validation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .taxonomy import StyleTaxonomy, default_taxonomy

VALID_SPLITS = frozenset({"train", "val", "test"})
VALID_RENDITIONS = frozenset({"photo", "rubbing", "hand-traced", "font", "scan"})


@dataclass
class Sample:
    id: str
    image: str
    style: str
    group_id: str
    style_alt: str = ""
    source_style: str = ""
    character: str = ""
    han: str = ""
    document_id: str = ""
    corpus: str = ""
    production: str = ""
    period: str = ""
    region: str = ""
    rendition: str = ""
    source_url: str = ""
    region_box: dict | None = None
    sha256: str = ""
    attribution: str = ""
    licence: str = ""
    label_source: str = ""
    annotator: str = ""
    split: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in ("", None)}

    @classmethod
    def from_dict(cls, row: dict) -> Sample:
        return cls(
            id=str(row["id"]),
            image=str(row["image"]),
            style=str(row["style"]),
            group_id=str(row.get("group_id") or row.get("document_id") or row["id"]),
            style_alt=str(row.get("style_alt", "")),
            source_style=str(row.get("source_style", "")),
            character=str(row.get("character", "")),
            han=str(row.get("han", "")),
            document_id=str(row.get("document_id", "")),
            corpus=str(row.get("corpus", "")),
            production=str(row.get("production", "")),
            period=str(row.get("period", "")),
            region=str(row.get("region", "")),
            rendition=str(row.get("rendition", "")),
            source_url=str(row.get("source_url", "")),
            region_box=row.get("region_box"),
            sha256=str(row.get("sha256", "")),
            attribution=str(row.get("attribution", "")),
            licence=str(row.get("licence", "")),
            label_source=str(row.get("label_source", "")),
            annotator=str(row.get("annotator", "")),
            split=str(row.get("split", "")),
            notes=str(row.get("notes", "")),
        )


@dataclass
class Prediction:
    id: str
    style: str
    style_alt: str = ""
    probabilities: dict[str, float] = field(default_factory=dict)
    image: str = ""
    model: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in ("", {})}

    @classmethod
    def from_dict(cls, row: dict) -> Prediction:
        return cls(
            id=str(row["id"]),
            style=str(row["style"]),
            style_alt=str(row.get("style_alt", "")),
            probabilities={str(k): float(v) for k, v in row.get("probabilities", row.get("p", {})).items()},
            image=str(row.get("image", "")),
            model=str(row.get("model", "")),
        )


def read_manifest(path: Path) -> list[Sample]:
    samples: list[Sample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(Sample.from_dict(json.loads(line)))
    return samples


def write_manifest(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def read_predictions(path: Path) -> list[Prediction]:
    preds: list[Prediction] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            preds.append(Prediction.from_dict(json.loads(line)))
    return preds


def write_predictions(path: Path, predictions: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pred in predictions:
            handle.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")


def validate_manifest(
    path: Path,
    *,
    taxonomy: StyleTaxonomy | None = None,
    check_images: bool = False,
    allow_auxiliary: bool = False,
) -> list[str]:
    """Validate a manifest JSONL file and return a list of error strings (empty if valid)."""
    tax = taxonomy or default_taxonomy()
    errors: list[str] = []
    samples = read_manifest(path)
    seen_ids: set[str] = set()
    group_splits: dict[str, set[str]] = {}

    for idx, sample in enumerate(samples, start=1):
        if sample.id in seen_ids:
            errors.append(f"line {idx}: duplicate sample id {sample.id!r}")
        seen_ids.add(sample.id)
        style_valid = tax.is_valid(sample.style, allow_auxiliary=allow_auxiliary)
        if not style_valid:
            errors.append(f"line {idx} ({sample.id}): unknown style {sample.style!r}")
        elif not tax.is_production_allowed(sample.style, sample.production):
            errors.append(
                f"line {idx} ({sample.id}): style {sample.style!r} is not allowed with "
                f"production {sample.production!r}"
            )
        if sample.style_alt:
            if not tax.is_valid(sample.style_alt):
                errors.append(f"line {idx} ({sample.id}): unknown style_alt {sample.style_alt!r}")
            elif style_valid and sample.style not in tax.auxiliary_ids:
                if not tax.are_adjacent(sample.style, sample.style_alt):
                    errors.append(
                        f"line {idx} ({sample.id}): style_alt {sample.style_alt!r} is not adjacent "
                        f"to {sample.style!r}"
                    )
                if not tax.is_production_allowed(sample.style_alt, sample.production):
                    errors.append(
                        f"line {idx} ({sample.id}): style_alt {sample.style_alt!r} is not allowed "
                        f"with production {sample.production!r}"
                    )
        if sample.split and sample.split not in VALID_SPLITS:
            errors.append(f"line {idx} ({sample.id}): invalid split {sample.split!r}")
        if sample.rendition and sample.rendition not in VALID_RENDITIONS:
            errors.append(f"line {idx} ({sample.id}): invalid rendition {sample.rendition!r}")
        if sample.split:
            group_splits.setdefault(sample.group_id, set()).add(sample.split)
        if check_images:
            img_path = (path.parent / sample.image).resolve()
            if not img_path.is_file():
                errors.append(f"line {idx} ({sample.id}): missing image {sample.image!r}")

    for group_id, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"group leakage: group_id {group_id!r} appears in multiple splits: {sorted(splits)}"
            )

    return errors
