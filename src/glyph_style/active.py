"""Active-learning queue selection and high-confidence non-adjacent label auditing."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

from .schema import Prediction, Sample
from .taxonomy import StyleTaxonomy, default_taxonomy


@dataclass(frozen=True)
class ScoredSample:
    sample: Sample
    uncertainty: float
    margin: float
    top_prob: float
    disagrees: bool
    reason: str


def _prediction_uncertainty(pred: Prediction) -> tuple[float, float, float]:
    """Return `(uncertainty_score, margin, top_prob)` where higher uncertainty = more valuable."""
    if not pred.probabilities:
        return (1.0, 0.0, 0.0)
    probs = sorted(pred.probabilities.values(), reverse=True)
    top1 = float(probs[0])
    top2 = float(probs[1]) if len(probs) > 1 else 0.0
    margin = max(0.0, top1 - top2)
    uncertainty = round(1.0 - 0.65 * margin - 0.35 * top1, 6)
    return (uncertainty, round(margin, 4), round(top1, 4))


def select_active_queue(
    samples: list[Sample],
    predictions: list[Prediction],
    *,
    already_annotated: set[str] | None = None,
    max_per_group: int = 3,
    max_per_corpus: int = 0,
    max_confidence: float | None = 0.85,
    limit: int = 0,
    taxonomy: StyleTaxonomy | None = None,
) -> list[ScoredSample]:
    """Select the most informative unannotated crops for human review."""
    tax = taxonomy or default_taxonomy()
    done = already_annotated or set()
    pred_by_id = {p.id: p for p in predictions}
    scored: list[ScoredSample] = []

    for sample in samples:
        if sample.id in done:
            continue
        pred = pred_by_id.get(sample.id)
        if pred is None:
            scored.append(ScoredSample(sample, 1.0, 0.0, 0.0, False, "unscored"))
            continue

        uncertainty, margin, top1 = _prediction_uncertainty(pred)
        disagrees = bool(
            sample.style
            and sample.style not in tax.auxiliary_ids
            and tax.is_valid(sample.style)
            and tax.is_valid(pred.style)
            and tax.to_coarse(sample.style) != tax.to_coarse(pred.style)
        )

        if max_confidence is not None and not disagrees and top1 > max_confidence:
            continue

        reason = (
            f"disagree(p={top1:.2f})"
            if disagrees
            else f"low-margin({margin:.2f},p={top1:.2f})"
        )
        scored.append(ScoredSample(sample, uncertainty, margin, top1, disagrees, reason))

    scored.sort(
        key=lambda item: (
            0 if item.disagrees else 1,
            -item.uncertainty,
            hashlib.sha1(item.sample.id.encode()).hexdigest(),
        )
    )

    selected: list[ScoredSample] = []
    per_group: Counter[str] = Counter()
    per_corpus: Counter[str] = Counter()
    for item in scored:
        if max_per_group > 0 and per_group[item.sample.group_id] >= max_per_group:
            continue
        corpus_key = item.sample.corpus or item.sample.group_id
        if max_per_corpus > 0 and per_corpus[corpus_key] >= max_per_corpus:
            continue
        selected.append(item)
        per_group[item.sample.group_id] += 1
        per_corpus[corpus_key] += 1
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def select_label_audit_queue(
    samples: list[Sample],
    predictions: list[Prediction],
    *,
    min_confidence: float = 0.90,
    taxonomy: StyleTaxonomy | None = None,
) -> list[ScoredSample]:
    """Flag likely ground-truth label errors: high-confidence non-adjacent model disagreements."""
    tax = taxonomy or default_taxonomy()
    pred_by_id = {p.id: p for p in predictions}
    flagged: list[ScoredSample] = []

    for sample in samples:
        if not sample.style or sample.style in tax.auxiliary_ids or not tax.is_valid(sample.style):
            continue
        pred = pred_by_id.get(sample.id)
        if pred is None or not tax.is_valid(pred.style):
            continue
        t_coarse = tax.to_coarse(sample.style)
        p_coarse = tax.to_coarse(pred.style)
        if p_coarse == t_coarse or tax.are_adjacent(t_coarse, p_coarse):
            continue
        if sample.style_alt and tax.to_coarse(sample.style_alt) == p_coarse:
            continue
        uncertainty, margin, top1 = _prediction_uncertainty(pred)
        if top1 < min_confidence:
            continue
        flagged.append(
            ScoredSample(
                sample=sample,
                uncertainty=uncertainty,
                margin=margin,
                top_prob=top1,
                disagrees=True,
                reason=f"audit-far({t_coarse}->{p_coarse},p={top1:.2f})",
            )
        )

    flagged.sort(key=lambda item: -item.top_prob)
    return flagged
