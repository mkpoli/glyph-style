"""Reflect confirmed `glyph-style` annotations back to Glyph Atlas (`/atlas/styles`)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from dataclasses import dataclass

from .schema import Sample
from .taxonomy import StyleTaxonomy, default_taxonomy

#: Maximum crops per `/atlas/styles` batch (matches Glyph Atlas `STYLE_BATCH`).
ATLAS_STYLE_BATCH = 48


@dataclass(frozen=True)
class AtlasSyncPlan:
    batches: list[dict]
    mapped_count: int
    skipped_count: int
    skipped_styles: dict[str, int]


def build_atlas_batches(
    samples: list[Sample],
    *,
    taxonomy: StyleTaxonomy | None = None,
    batch_size: int = ATLAS_STYLE_BATCH,
) -> AtlasSyncPlan:
    """Group samples into Glyph Atlas `/atlas/styles` batch payloads."""
    tax = taxonomy or default_taxonomy()
    by_style: dict[str, list[dict]] = defaultdict(list)
    skipped_styles: dict[str, int] = defaultdict(int)
    mapped_count = 0
    skipped_count = 0

    for sample in samples:
        if not tax.is_valid(sample.style, allow_auxiliary=True):
            skipped_count += 1
            skipped_styles[sample.style] += 1
            continue
        mapped = tax.to_glyph_atlas(sample.style)
        if not mapped or mapped in ("mixed", "unassessed"):
            skipped_count += 1
            skipped_styles[sample.style] += 1
            continue
        by_style[mapped].append({"id": sample.id})
        mapped_count += 1

    batches: list[dict] = []
    for style_name in sorted(by_style):
        crops = by_style[style_name]
        for start in range(0, len(crops), batch_size):
            batches.append(
                {
                    "id": str(uuid.uuid4()),
                    "style": style_name,
                    "crops": crops[start : start + batch_size],
                }
            )
    return AtlasSyncPlan(
        batches=batches,
        mapped_count=mapped_count,
        skipped_count=skipped_count,
        skipped_styles=dict(sorted(skipped_styles.items())),
    )


def post_atlas_batches(
    batches: list[dict],
    api_url: str,
    *,
    cookie: str = "",
    bearer: str = "",
    timeout: float = 30.0,
) -> dict:
    """POST `/atlas/styles` batches to a Glyph Atlas server and return aggregate counts."""
    endpoint = api_url.rstrip("/") + "/atlas/styles"
    saved = 0
    refused: list[dict] = []
    headers = {"content-type": "application/json"}
    if cookie:
        headers["cookie"] = cookie
    if bearer:
        headers["authorization"] = f"Bearer {bearer}"

    for batch in batches:
        data = json.dumps(batch, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        saved += len(body.get("crops", []))
        refused.extend(body.get("refused", []))

    return {"endpoint": endpoint, "batches": len(batches), "saved": saved, "refused": refused}
