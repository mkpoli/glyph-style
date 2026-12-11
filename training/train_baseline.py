"""Train a baseline style classifier with leak-free group splits and adjacent-only soft targets.

Supports:
- Soft `0.7 / 0.3` targets when an adjacent `style_alt` is present.
- Adjacent-only label smoothing (`0.05` for `human-crop` / `unit-verified` / `synthetic-font`,
  `0.20` for `document-confirmed`) derived from `styles.yaml`'s `adjacency` graph.
- Read-only external Calli-Tongji evaluation (`--eval-calli-tongji`, never trained on).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from glyph_style.metrics import classification_scores
from glyph_style.preprocess import MEAN, STD, prepare, tensor
from glyph_style.schema import Sample, read_manifest
from glyph_style.taxonomy import StyleTaxonomy, default_taxonomy

DEFAULT_BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"


def assign_group_splits(samples: list[Sample], *, level: str = "coarse") -> dict[str, str]:
    """Assign each `group_id` wholly to `train`, `val`, or `test` if not already split."""
    tax = default_taxonomy()
    existing = {s.group_id: s.split for s in samples if s.split}
    if len(existing) == len({s.group_id for s in samples}):
        return existing

    groups_by_label: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        label = tax.to_coarse(s.style) if level == "coarse" else s.style
        groups_by_label[label].add(s.group_id)

    order = {
        label: sorted(gids, key=lambda gid: hashlib.sha1(gid.encode("utf-8")).hexdigest())
        for label, gids in groups_by_label.items()
    }
    assigned: dict[str, str] = dict(existing)
    for part in ("test", "val"):
        for label in sorted(order, key=lambda lbl: (len(order[lbl]), lbl)):
            wanted = max(1, round(len(order[label]) / 5)) if part == "test" else 1
            held = sum(assigned.get(g) == part for g in order[label])
            for gid in order[label]:
                if held >= wanted:
                    break
                if gid not in assigned:
                    assigned[gid] = part
                    held += 1
    for gids in order.values():
        for gid in gids:
            assigned.setdefault(gid, "train")
    return assigned


def soft_target(
    label: str,
    alt_label: str,
    label_source: str,
    classes: list[str],
    tax: StyleTaxonomy,
) -> np.ndarray:
    """Build a soft probability target vector using `style_alt` (0.7/0.3) and adjacent-only smoothing."""
    vec = np.zeros(len(classes), dtype=np.float32)
    idx = classes.index(label)
    if alt_label and alt_label in classes and alt_label != label:
        vec[idx] = 0.7
        vec[classes.index(alt_label)] = 0.3
        return vec

    eps = 0.20 if label_source == "document-confirmed" else 0.05
    neighbors = [c for c in classes if c != label and tax.are_adjacent(label, c)]
    if neighbors and eps > 0:
        vec[idx] = 1.0 - eps
        share = eps / len(neighbors)
        for nb in neighbors:
            vec[classes.index(nb)] = share
    else:
        vec[idx] = 1.0
    return vec


def thicken(image: Image.Image, rng: random.Random) -> Image.Image:
    """Thin or thicken strokes by 1–2 px to simulate ink-weight variation."""
    step = rng.choice([-2, -1, 0, 0, 1, 2])
    if step > 0:
        return image.filter(ImageFilter.MinFilter(2 * step + 1))
    if step < 0:
        return image.filter(ImageFilter.MaxFilter(-2 * step + 1))
    return image


def augment(
    image: Image.Image,
    rng: random.Random,
    *,
    allow_thicken: bool = True,
    max_angle: float = 2.0,
) -> Image.Image:
    """Apply optional stroke-weight perturbation and gentle affine jitter."""
    if allow_thicken:
        image = thicken(image, rng)
    angle = math.radians(rng.uniform(-max_angle, max_angle))
    scale = rng.uniform(0.9, 1.08)
    dx, dy = (rng.uniform(-0.05, 0.05) * side for side in image.size)
    cx, cy = image.width / 2, image.height / 2
    a, b = math.cos(angle) / scale, math.sin(angle) / scale
    c = cx - a * (cx + dx) - b * (cy + dy)
    d, e = -math.sin(angle) / scale, math.cos(angle) / scale
    f = cy - d * (cx + dx) - e * (cy + dy)
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )


def _batches(rows, images, classes, tax, *, size, rng, train, allow_thicken, max_angle):
    order = rows[:]
    if train:
        counts = Counter(row["label"] for row in rows)
        weights = [1.0 / counts[row["label"]] for row in rows]
        order = rng.choices(rows, weights=weights, k=len(rows))
    for start in range(0, len(order), size):
        chunk = order[start : start + size]
        arrays = [
            tensor(
                augment(images[r["id"]], rng, allow_thicken=allow_thicken, max_angle=max_angle)
                if train
                else images[r["id"]]
            )
            for r in chunk
        ]
        targets = [
            soft_target(r["label"], r.get("alt", ""), r.get("label_source", ""), classes, tax)
            for r in chunk
        ]
        yield np.stack(arrays), np.stack(targets)


def _predict_logits(model, rows, images, classes, tax, device, *, batch_size=128) -> np.ndarray:
    import torch

    chunks = []
    model.eval()
    autocast_device = "cuda" if device == "cuda" else "cpu"
    with torch.no_grad(), torch.autocast(autocast_device, enabled=device == "cuda", dtype=torch.bfloat16):
        for x, _ in _batches(
            rows,
            images,
            classes,
            tax,
            size=batch_size,
            rng=random.Random(0),
            train=False,
            allow_thicken=False,
            max_angle=0.0,
        ):
            chunks.append(model(torch.as_tensor(x, device=device)).float().cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(classes)), dtype=np.float32)


def _predict_labels(model, rows, images, classes, tax, device, *, batch_size=128) -> list[str]:
    logits = _predict_logits(model, rows, images, classes, tax, device, batch_size=batch_size)
    return [classes[int(i)] for i in logits.argmax(axis=1)]


def fit_temperature(logits: np.ndarray, truth_indices: np.ndarray) -> float:
    """Fit a scalar temperature T on validation logits by minimizing cross-entropy NLL."""
    from scipy.optimize import minimize_scalar

    if len(logits) == 0:
        return 1.0

    def nll(temp: float) -> float:
        scaled = logits / temp
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-log_probs[np.arange(len(truth_indices)), truth_indices].mean())

    res = minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded")
    return round(float(res.x), 4) if res.success else 1.0


def evaluate_calli_tongji(
    model, classes: list[str], archive: Path, device: str, *, size: int, mode: str
) -> dict:
    """Evaluate a trained model on Calli-Tongji as an external read-only benchmark (never trained on)."""
    tax = default_taxonomy()
    rows = []
    images: dict[str, Image.Image] = {}
    with zipfile.ZipFile(archive) as z:
        table = z.read("Calli-Tongji/dataset.txt").decode("utf-8").splitlines()
        for line in table[1:]:
            if not line.strip():
                continue
            number, path, label, _code, _dynasty = line.split()
            _writer, script = label.rsplit("-", 1)
            style = tax.map_external("calli_tongji", script)
            if style not in classes:
                continue
            member = "Calli-Tongji/" + path.replace("\\", "/")
            rows.append({"id": number, "label": style})
            images[number] = prepare(Image.open(io.BytesIO(z.read(member))), size=size, mode=mode)
    truth = [r["label"] for r in rows]
    guess = _predict_labels(model, rows, images, classes, tax, device)
    return classification_scores(truth, guess, sorted(set(truth) | set(guess)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", type=Path, help="Open-licence training/benchmark manifest.jsonl")
    parser.add_argument("--out", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--level", choices=["coarse", "fine"], default="coarse")
    parser.add_argument("--mode", choices=["binarise", "grayscale", "dual"], default="binarise")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--no-pretrained", action="store_true", help="Train backbone from scratch")
    parser.add_argument("--thicken", action="store_true", help="Enable stroke-thickening augmentation")
    parser.add_argument("--max-angle", type=float, default=2.0, help="Max rotation degrees (default 2.0)")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--eval-calli-tongji", type=Path, default=None, help="Optional external Calli-Tongji zip"
    )
    args = parser.parse_args()

    import timm
    import torch
    import torch.nn.functional as F

    tax = default_taxonomy()
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    samples = [s for s in read_manifest(args.manifest) if s.style not in tax.auxiliary_ids]
    splits = assign_group_splits(samples, level=args.level)

    rows = []
    images: dict[str, Image.Image] = {}
    for s in samples:
        label = tax.to_coarse(s.style) if args.level == "coarse" else s.style
        alt = (
            (tax.to_coarse(s.style_alt) if args.level == "coarse" else s.style_alt)
            if s.style_alt
            else ""
        )
        img_path = (args.manifest.parent / s.image).resolve()
        with Image.open(img_path) as img:
            images[s.id] = prepare(img, size=args.size, mode=args.mode)
        rows.append(
            {
                "id": s.id,
                "label": label,
                "alt": alt,
                "label_source": s.label_source,
                "group_id": s.group_id,
                "split": s.split or splits[s.group_id],
            }
        )

    classes = sorted({r["label"] for r in rows})
    by = {part: [r for r in rows if r["split"] == part] for part in ("train", "val", "test")}
    if not by["train"] or not by["val"]:
        raise SystemExit("manifest must contain non-empty train and val splits")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = timm.create_model(
        args.backbone, pretrained=not args.no_pretrained, num_classes=len(classes)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * max(1, math.ceil(len(by["train"]) / args.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1
    )

    args.out.mkdir(parents=True, exist_ok=True)
    best_f1, started, history = -1.0, time.time(), []
    allow_thicken = bool(args.thicken and args.mode in ("binarise", "dual"))

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for x, y_soft in _batches(
            by["train"],
            images,
            classes,
            tax,
            size=args.batch,
            rng=rng,
            train=True,
            allow_thicken=allow_thicken,
            max_angle=args.max_angle,
        ):
            with torch.autocast("cuda", enabled=device == "cuda", dtype=torch.bfloat16):
                logits = model(torch.as_tensor(x, device=device))
                loss = F.cross_entropy(logits, torch.as_tensor(y_soft, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        val_guess = _predict_labels(model, by["val"], images, classes, tax, device)
        val_scores = classification_scores([r["label"] for r in by["val"]], val_guess, classes)
        history.append(
            {
                "epoch": epoch + 1,
                "mean_train_loss": round(sum(losses) / len(losses), 4),
                "val_macro_f1": val_scores["macro_f1"],
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if val_scores["macro_f1"] > best_f1:
            best_f1 = val_scores["macro_f1"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": classes,
                    "taxonomy_version": tax.version,
                    "checkpoint": args.backbone,
                    "size": args.size,
                    "prepare_mode": args.mode,
                    "mean": MEAN,
                    "std": STD,
                    "level": args.level,
                    "manifest_sha256": manifest_sha,
                    "epoch": epoch + 1,
                },
                args.out / "best.pt",
            )

    state = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    val_logits = _predict_logits(model, by["val"], images, classes, tax, device)
    val_truth_idx = np.array([classes.index(r["label"]) for r in by["val"]], dtype=int)
    temperature = fit_temperature(val_logits, val_truth_idx)
    state["temperature"] = temperature
    torch.save(state, args.out / "best.pt")

    test_scores = None
    if by["test"]:
        test_guess = _predict_labels(model, by["test"], images, classes, tax, device)
        test_scores = classification_scores([r["label"] for r in by["test"]], test_guess, classes)

    report = {
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "taxonomy_version": tax.version,
        "classes": classes,
        "splits": {k: len(v) for k, v in by.items()},
        "model": {
            "backbone": args.backbone,
            "pretrained": not args.no_pretrained,
            "size": args.size,
            "prepare_mode": args.mode,
            "allow_thicken": allow_thicken,
            "max_angle": args.max_angle,
            "soft_adjacent_targets": True,
            "temperature": temperature,
            "level": args.level,
            "epochs": args.epochs,
            "seed": args.seed,
            "best_val_macro_f1": best_f1,
            "seconds": round(time.time() - started, 1),
        },
        "history": history,
        "test": test_scores,
    }
    if args.eval_calli_tongji:
        report["external_calli_tongji"] = evaluate_calli_tongji(
            model, classes, args.eval_calli_tongji, device, size=args.size, mode=args.mode
        )
    (args.out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["test"] or history[-1], ensure_ascii=False))


if __name__ == "__main__":
    main()
