"""Standalone evaluator for `glyph-style` benchmarks.

Scores a `predictions.jsonl` file (`{"id": "...", "pred": "..."}`) against a benchmark
`manifest.jsonl` (`{"id": "...", "style": "...", "split": "test", ...}`) and reports:
- Top-1 accuracy
- Macro-F1 & per-class precision / recall / F1
- Far-error rate (errors outside adjacent continuum pairs)
- Confusion matrix
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

COARSE_MAP = {
    "fangsong": "ming",
    "regular/woodblock": "regular",
    "ming/woodblock": "ming",
    "ming/old": "ming",
    "ming/modern": "ming",
    "gothic/square": "gothic",
    "gothic/rounded": "gothic",
    "seal/small": "seal",
    "clerical/modern": "clerical",
}

NEAR_PAIRS = frozenset(
    {
        frozenset(("regular", "running")),
        frozenset(("running", "cursive")),
        frozenset(("regular", "ming")),
        frozenset(("ming", "gothic")),
        frozenset(("regular", "clerical")),
        frozenset(("clerical", "seal")),
    }
)


def normalize_label(label: str, *, coarse: bool = True) -> str:
    clean = label.strip().lower()
    if coarse:
        return COARSE_MAP.get(clean, clean.split("/", 1)[0])
    return clean


def score_predictions(
    truth_rows: list[dict],
    preds_by_id: dict[str, str],
    *,
    coarse: bool = True,
) -> dict:
    classes = sorted({normalize_label(r["style"], coarse=coarse) for r in truth_rows})
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()
    confusion: dict[str, Counter[str]] = defaultdict(Counter)

    total = 0
    correct = 0
    far_errors = 0
    missing = 0

    for row in truth_rows:
        sample_id = str(row["id"])
        gold = normalize_label(row["style"], coarse=coarse)
        support[gold] += 1
        total += 1
        if sample_id not in preds_by_id:
            missing += 1
            fn[gold] += 1
            confusion[gold]["<missing>"] += 1
            far_errors += 1
            continue
        pred = normalize_label(preds_by_id[sample_id], coarse=coarse)
        confusion[gold][pred] += 1
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1
            if frozenset((gold, pred)) not in NEAR_PAIRS:
                far_errors += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for cls in classes:
        c_tp, c_fp, c_fn = tp[cls], fp[cls], fn[cls]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[cls] = {
            "support": support[cls],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "samples": total,
        "missing": missing,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "far_error_rate": round(far_errors / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", default="test", help="Split to evaluate (or 'all')")
    parser.add_argument("--fine", action="store_true", help="Do not collapse fine tags to 7 coarse classes")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    truth = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if args.split == "all" or row.get("split") == args.split:
            truth.append(row)

    preds: dict[str, str] = {}
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        preds[str(row["id"])] = str(row.get("pred") or row.get("style") or "")

    report = score_predictions(truth, preds, coarse=not args.fine)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
