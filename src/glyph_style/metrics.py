"""Evaluation metrics at coarse, fine, set, adjacent/far, per-corpus, and per-group granularity."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .schema import Prediction, Sample
from .taxonomy import StyleTaxonomy, default_taxonomy

MISSING_LABEL = "__missing__"


def classification_scores(
    truth: list[str],
    guess: list[str],
    labels: list[str],
    *,
    ignore_for_macro: frozenset[str] = frozenset({MISSING_LABEL}),
) -> dict:
    """Compute accuracy, macro F1, per-class precision/recall/F1, and confusion matrix.

    Missing predictions (`__missing__`) are counted as errors in accuracy and recall
    rather than dropped.
    """
    col_labels = list(labels)
    if any(g == MISSING_LABEL for g in guess) and MISSING_LABEL not in col_labels:
        col_labels.append(MISSING_LABEL)
    row_index = {label: i for i, label in enumerate(labels)}
    col_index = {label: i for i, label in enumerate(col_labels)}
    confusion = np.zeros((len(labels), len(col_labels)), dtype=int)

    for t, g in zip(truth, guess, strict=True):
        if t in row_index and g in col_index:
            confusion[row_index[t], col_index[g]] += 1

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
        if support > 0 and name not in ignore_for_macro:
            f1s.append(f1)

    total = int(confusion.sum())
    correct = sum(int(confusion[i, i]) for i in range(len(labels)))
    acc = float(correct / total) if total else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return {
        "samples": total,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion": {
            "rows_truth": labels,
            "columns_prediction": col_labels,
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
    """Evaluate predictions across coarse, fine, set, adjacent/far, corpus, and group levels."""
    tax = taxonomy or default_taxonomy()
    pred_by_id = {p.id: p for p in predictions}
    evaluated_samples: list[Sample] = [
        s for s in samples if (not split or s.split == split) and s.style not in tax.auxiliary_ids
    ]

    coarse_truth: list[str] = []
    coarse_guess: list[str] = []
    fine_pairs: list[tuple[str, str]] = []
    by_group: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_corpus: dict[str, list[tuple[str, str]]] = defaultdict(list)
    missing = 0

    strict_total = 0
    strict_correct = 0
    set_correct = 0
    adjacent_errors = 0
    far_errors = 0

    for s in evaluated_samples:
        t_coarse = tax.to_coarse(s.style)
        alt_coarse = tax.to_coarse(s.style_alt) if s.style_alt else ""
        pred = pred_by_id.get(s.id)
        if pred is None:
            missing += 1
            g_coarse = MISSING_LABEL
            g_raw = MISSING_LABEL
        else:
            g_coarse = tax.to_coarse(pred.style)
            g_raw = pred.style

        coarse_truth.append(t_coarse)
        coarse_guess.append(g_coarse)
        by_group[s.group_id].append((t_coarse, g_coarse))
        by_corpus[s.corpus or "unknown"].append((t_coarse, g_coarse))

        if not alt_coarse:
            strict_total += 1
            if g_coarse == t_coarse:
                strict_correct += 1

        accepted = {t_coarse} | ({alt_coarse} if alt_coarse else set())
        if g_coarse in accepted:
            set_correct += 1
        elif g_coarse != MISSING_LABEL and any(tax.are_adjacent(a, g_coarse) for a in accepted):
            adjacent_errors += 1
        else:
            far_errors += 1

        if "/" in s.style:
            fine_pairs.append((s.style, g_raw))

    coarse_labels = [
        c for c in tax.coarse_ids if c in set(coarse_truth) | (set(coarse_guess) - {MISSING_LABEL})
    ]
    coarse_report = classification_scores(coarse_truth, coarse_guess, coarse_labels)

    fine_report = None
    if fine_pairs:
        fine_truth = [t for t, _ in fine_pairs]
        fine_guess = [g for _, g in fine_pairs]
        fine_only_preds = [g for g in fine_guess if "/" in g]
        coarse_fallback_count = sum(1 for _, g in fine_pairs if g != MISSING_LABEL and "/" not in g)
        if fine_only_preds:
            fine_labels = sorted(set(fine_truth) | set(fine_only_preds))
            mapped_guess = [g if g in fine_labels else MISSING_LABEL for g in fine_guess]
            fine_report = classification_scores(fine_truth, mapped_guess, fine_labels)
            fine_report["coarse_only_predictions"] = coarse_fallback_count

    per_group: dict[str, dict] = {}
    group_accs: list[float] = []
    for group_id, pairs in sorted(by_group.items()):
        correct = sum(t == g for t, g in pairs)
        acc = correct / len(pairs)
        group_accs.append(acc)
        counts = Counter(g for _, g in pairs)
        per_group[group_id] = {
            "samples": len(pairs),
            "accuracy": round(acc, 4),
            "predicted": dict(sorted(counts.items())),
        }

    per_corpus: dict[str, dict] = {}
    for corpus_name, pairs in sorted(by_corpus.items()):
        correct = sum(t == g for t, g in pairs)
        per_corpus[corpus_name] = {
            "samples": len(pairs),
            "accuracy": round(correct / len(pairs), 4),
        }

    n = len(evaluated_samples)
    return {
        "evaluated": n,
        "missing_predictions": missing,
        "split": split or "all",
        "strict_accuracy": round(strict_correct / strict_total, 4) if strict_total else 0.0,
        "set_accuracy": round(set_correct / n, 4) if n else 0.0,
        "adjacent_error_rate": round(adjacent_errors / n, 4) if n else 0.0,
        "far_error_rate": round(far_errors / n, 4) if n else 0.0,
        "group_macro_accuracy": round(float(np.mean(group_accs)), 4) if group_accs else 0.0,
        "coarse": coarse_report,
        "fine": fine_report,
        "per_corpus": per_corpus,
        "per_group": per_group,
    }
