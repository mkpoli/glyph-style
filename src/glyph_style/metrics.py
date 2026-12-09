"""Evaluation metrics at coarse, fine, and per-group granularity."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .schema import Prediction, Sample
from .taxonomy import StyleTaxonomy, default_taxonomy


def classification_scores(truth: list[str], guess: list[str], labels: list[str]) -> dict:
    """Compute accuracy, macro F1, per-class precision/recall/F1, and confusion matrix."""
    index = {label: i for i, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    for t, g in zip(truth, guess, strict=True):
        if t in index and g in index:
            confusion[index[t], index[g]] += 1

    per_class: dict[str, dict] = {}
    f1s: list[float] = []
    for i, name in enumerate(labels):
        tp = int(confusion[i, i])
        support = int(confusion[i].sum())
        predicted = int(confusion[:, i].sum())
        recall = tp / support if support else math.nan
        precision = tp / predicted if predicted else 0.0
        f1 = 0.0 if not tp else (2 * precision * recall / (precision + recall))
        per_class[name] = {
            "support": support,
            "predicted": predicted,
            "precision": round(float(precision), 4),
            "recall": None if math.isnan(recall) else round(float(recall), 4),
            "f1": None if support == 0 else round(float(f1), 4),
        }
        if support > 0:
            f1s.append(f1)

    total = int(confusion.sum())
    acc = float(np.trace(confusion) / total) if total else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return {
        "samples": total,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion": {
            "labels": labels,
            "matrix": confusion.tolist(),
        },
    }


def evaluate(
    samples: list[Sample],
    predictions: list[Prediction],
    *,
    taxonomy: StyleTaxonomy | None = None,
    split: str | None = None,
) -> dict:
    """Evaluate predictions against ground-truth samples at coarse, fine, and group levels."""
    tax = taxonomy or default_taxonomy()
    pred_by_id = {p.id: p for p in predictions}
    paired: list[tuple[Sample, Prediction]] = []
    missing = 0
    for sample in samples:
        if split and sample.split != split:
            continue
        if sample.style in tax.auxiliary_ids:
            continue
        pred = pred_by_id.get(sample.id)
        if pred is None:
            missing += 1
            continue
        paired.append((sample, pred))

    coarse_truth = [tax.to_coarse(s.style) for s, _ in paired]
    coarse_guess = [tax.to_coarse(p.style) for _, p in paired]
    coarse_labels = [c for c in tax.coarse_ids if c in set(coarse_truth) | set(coarse_guess)]
    coarse_report = classification_scores(coarse_truth, coarse_guess, coarse_labels)

    has_fine = any("/" in s.style for s, _ in paired) and any("/" in p.style for _, p in paired)
    fine_report = None
    if has_fine:
        fine_truth = [s.style for s, _ in paired]
        fine_guess = [p.style for _, p in paired]
        fine_labels = sorted(set(fine_truth) | set(fine_guess))
        fine_report = classification_scores(fine_truth, fine_guess, fine_labels)

    by_group: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for s, p in paired:
        by_group[s.group_id].append((tax.to_coarse(s.style), tax.to_coarse(p.style)))

    per_group: dict[str, dict] = {}
    for group_id, pairs in sorted(by_group.items()):
        correct = sum(t == g for t, g in pairs)
        counts = Counter(g for _, g in pairs)
        per_group[group_id] = {
            "samples": len(pairs),
            "accuracy": round(correct / len(pairs), 4),
            "predicted": dict(sorted(counts.items())),
        }

    return {
        "evaluated": len(paired),
        "missing_predictions": missing,
        "split": split or "all",
        "coarse": coarse_report,
        "fine": fine_report,
        "per_group": per_group,
    }
