#!/usr/bin/env python3
"""Build an interactive 2D latent-space glyph explorer from a glyph-style checkpoint and benchmark."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def _fit_tile(img: Image.Image, tile_size: int) -> Image.Image:
    """Aspect-preserving fit into a clean square tile with light paper background."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    pad = max(2, tile_size // 16)
    inner = tile_size - 2 * pad
    scale = min(inner / max(w, 1), inner / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tile_size, tile_size), (255, 255, 255))
    canvas.paste(resized, ((tile_size - nw) // 2, (tile_size - nh) // 2))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--sheet-cols", type=int, default=32)
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--min-dist", type=float, default=0.14)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    import torch
    import umap

    from glyph_style.model import StyleClassifier, _softmax
    from glyph_style.preprocess import prepare, tensor

    bench_dir = args.bench_dir.resolve()
    out_dir = args.out.resolve()
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    with (bench_dir / "manifest.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    n = len(rows)
    print(f"Loaded {n:,} manifest rows from {bench_dir.name}", flush=True)

    clf = StyleClassifier(args.model, device=args.device)
    assert clf.backend == "torch", "PyTorch checkpoint (.pt) required for penultimate feature extraction"
    classes = list(clf.classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    splits = ["train", "val", "test"]
    split_to_idx = {s: i for i, s in enumerate(splits)}

    embeddings: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    tile_size = args.tile_size
    cols = args.sheet_cols
    per_sheet = cols * cols
    num_sheets = math.ceil(n / per_sheet)
    sheet_px = tile_size * cols
    current_sheet_idx = -1
    current_sheet: Image.Image | None = None

    def flush_sheet(idx: int, img: Image.Image | None) -> None:
        if img is not None and idx >= 0:
            p = sheets_dir / f"sheet_{idx:02d}.webp"
            img.save(p, format="WEBP", quality=84, method=4)

    print(f"Extracting {clf.size}px embeddings on {clf._device} and packing {num_sheets} sprite sheets...", flush=True)
    with torch.inference_mode():
        for start in range(0, n, args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            arrays = []
            for offset, row in enumerate(batch_rows):
                gi = start + offset
                s_idx = gi // per_sheet
                if s_idx != current_sheet_idx:
                    flush_sheet(current_sheet_idx, current_sheet)
                    current_sheet_idx = s_idx
                    current_sheet = Image.new("RGB", (sheet_px, sheet_px), (255, 255, 255))
                cell = gi % per_sheet
                cx = (cell % cols) * tile_size
                cy = (cell // cols) * tile_size

                with Image.open(bench_dir / row["image"]) as im:
                    im_copy = im.copy()
                assert current_sheet is not None
                current_sheet.paste(_fit_tile(im_copy, tile_size), (cx, cy))
                arrays.append(
                    tensor(
                        prepare(im_copy, size=clf.size, mode=clf.prepare_mode),
                        mean=clf.mean,
                        std=clf.std,
                    )
                )

            x = torch.as_tensor(np.stack(arrays, axis=0), device=clf._device)
            feats = clf._model.forward_features(x)
            emb = clf._model.forward_head(feats, pre_logits=True)
            logits = clf._model.head.fc(emb) if hasattr(clf._model.head, "fc") else clf._model.forward_head(feats)
            embeddings.append(emb.float().cpu().numpy())
            all_logits.append(logits.float().cpu().numpy())
            if (start // args.batch_size) % 20 == 0:
                print(f"  {min(start + args.batch_size, n):,}/{n:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    flush_sheet(current_sheet_idx, current_sheet)

    emb_mat = np.concatenate(embeddings, axis=0)
    logits_mat = np.concatenate(all_logits, axis=0)
    probs_mat = _softmax(logits_mat / clf.temperature)
    pred_idx = probs_mat.argmax(axis=1)
    pred_conf = probs_mat.max(axis=1)

    # L2 normalize for cosine UMAP
    norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
    emb_norm = emb_mat / np.maximum(norms, 1e-8)

    print(f"Running UMAP on {emb_norm.shape} (n_neighbors={args.n_neighbors}, min_dist={args.min_dist})...", flush=True)
    t_umap = time.perf_counter()
    reducer = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric="cosine",
        random_state=42,
        n_epochs=250,
    )
    xy = reducer.fit_transform(emb_norm).astype(np.float32)
    print(f"UMAP done in {time.perf_counter() - t_umap:.1f}s", flush=True)

    # Normalize to [0.04, 0.96] preserving aspect ratio
    min_x, max_x = float(xy[:, 0].min()), float(xy[:, 0].max())
    min_y, max_y = float(xy[:, 1].min()), float(xy[:, 1].max())
    span = max(max_x - min_x, max_y - min_y, 1e-6)
    cx_mid = 0.5 * (min_x + max_x)
    cy_mid = 0.5 * (min_y + max_y)
    nx = 0.5 + (xy[:, 0] - cx_mid) / span * 0.92
    ny = 0.5 + (xy[:, 1] - cy_mid) / span * 0.92

    # Build compact metadata
    groups: list[str] = []
    group_map: dict[str, int] = {}
    sources: list[str] = []
    source_map: dict[str, int] = {}
    points = []
    style_coords: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(classes))}

    for i, row in enumerate(rows):
        g = str(row.get("group_id") or "")
        if g not in group_map:
            group_map[g] = len(groups)
            groups.append(g)
        src = str(row.get("source") or "")
        if src not in source_map:
            source_map[src] = len(sources)
            sources.append(src)
        t_idx = class_to_idx.get(row["style"], -1)
        p_idx = int(pred_idx[i])
        conf_int = int(round(float(pred_conf[i]) * 1000))
        sp_idx = split_to_idx.get(row.get("split", "train"), 0)
        han = str(row.get("han") or "")
        x_val = round(float(nx[i]), 5)
        y_val = round(float(ny[i]), 5)
        if t_idx >= 0:
            style_coords[t_idx].append((x_val, y_val))
        points.append([x_val, y_val, t_idx, p_idx, conf_int, sp_idx, han, group_map[g], source_map[src]])

    centroids = []
    for i, cls in enumerate(classes):
        pts = style_coords[i]
        if pts:
            xs = sorted(p[0] for p in pts)
            ys = sorted(p[1] for p in pts)
            # Median is much cleaner than mean for UMAP cluster label placement
            mx = xs[len(xs) // 2]
            my = ys[len(ys) // 2]
            centroids.append({"style": cls, "x": round(mx, 4), "y": round(my, 4), "count": len(pts)})

    test_total = sum(1 for r in rows if r.get("split") == "test")
    test_correct = sum(
        1 for i, r in enumerate(rows) if r.get("split") == "test" and class_to_idx.get(r["style"], -1) == int(pred_idx[i])
    )

    payload = {
        "meta": {
            "model": f"glyph-style/{args.model.parent.name}",
            "dataset": bench_dir.name,
            "count": n,
            "embed_dim": int(emb_mat.shape[1]),
            "temperature": round(float(clf.temperature), 4),
            "classes": classes,
            "splits": splits,
            "tile_size": tile_size,
            "sheet_cols": cols,
            "num_sheets": num_sheets,
            "test_total": test_total,
            "test_acc": round(test_correct / max(test_total, 1), 4),
            "centroids": centroids,
        },
        "groups": groups,
        "sources": sources,
        "points": points,
    }
    (out_dir / "data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    total_sheet_mb = sum(p.stat().st_size for p in sheets_dir.glob("*.webp")) / 1e6
    data_mb = (out_dir / "data.json").stat().st_size / 1e6
    print(
        f"Done in {time.perf_counter() - t0:.1f}s! data.json={data_mb:.2f} MB, "
        f"{num_sheets} sheets={total_sheet_mb:.2f} MB, test_acc={100*test_correct/max(test_total,1):.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
