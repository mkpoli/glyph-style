#!/usr/bin/env python3
"""Build a fast, large-scale 2D or 3D latent-space glyph explorer from glyph-style + Glyph Atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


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


def _is_han_unicode(u: str | None) -> bool:
    if not u:
        return False
    s = str(u).strip()
    if s.startswith("U+") or s.startswith("u+"):
        try:
            cp = int(s[2:], 16)
        except ValueError:
            return False
    elif len(s) == 1:
        cp = ord(s)
    else:
        return False
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x3FFFF
    )


def _norm_han(u: str | None) -> str:
    if not u:
        return ""
    s = str(u).strip()
    if s.startswith(("U+", "u+")):
        return "U+" + s[2:].upper()
    if len(s) == 1:
        return f"U+{ord(s):04X}"
    return s


def _gather_atlas_samples(
    atlas_root: Path,
    valid_styles: set[str],
    *,
    per_doc: int,
    pages_per_doc: int,
    max_extra: int,
    seed: int = 42,
) -> list[dict]:
    """Sample balanced, Hanzi-only crops across confirmed books in Glyph Atlas work/."""
    import pyarrow.parquet as pq
    import yaml

    # Reuse image index loader from batch_predict_atlas
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from batch_predict_atlas import find_cached_page, load_image_index

    confirmed = yaml.safe_load(
        (atlas_root / "data/vocab/document-styles.yaml").read_text(encoding="utf-8")
    )["documents"]
    image_index = load_image_index(atlas_root)
    rng = random.Random(seed)
    reviewed = json.loads((Path(__file__).parent / "crop-styles.json").read_text(encoding="utf-8"))["crops"]
    crop_styles = {k: v for k, v in reviewed.items() if v in valid_styles}

    # Group confirmed docs by style so we can balance if needed
    doc_style = {k: v.get("style") for k, v in confirmed.items() if v.get("style") in valid_styles}
    corpora = sorted(p.parent.name for p in (atlas_root / "work").glob("*/units.parquet"))

    by_doc: dict[str, list[dict]] = defaultdict(list)
    seen_docs: set[str] = set()

    for corpus_name in corpora:
        units_path = atlas_root / "work" / corpus_name / "units.parquet"
        pages_path = atlas_root / "work" / corpus_name / "pages.parquet"
        if not pages_path.is_file():
            continue
        p_schema = set(pq.read_schema(pages_path).names)
        if not {"id", "document_id", "image"}.issubset(p_schema):
            continue
        ptab = pq.read_table(pages_path, columns=["id", "document_id", "image"]).to_pylist()
        doc_pages: dict[str, list[tuple[str, Path]]] = defaultdict(list)
        for r in ptab:
            doc = r["document_id"]
            if doc not in doc_style or doc in seen_docs:
                continue
            sha = image_index.get(r["image"])
            if not sha:
                continue
            img_p = find_cached_page(atlas_root, sha)
            if img_p is not None:
                doc_pages[doc].append((r["id"], img_p))
        # Pick up to pages_per_doc spread-out pages per doc so page decoding stays fast
        page_info: dict[str, tuple[str, Path]] = {}
        for doc, plist in doc_pages.items():
            if len(plist) > pages_per_doc:
                step = len(plist) / pages_per_doc
                chosen = [plist[int((i + 0.5) * step)] for i in range(pages_per_doc)]
            else:
                chosen = plist
            for pid, img_p in chosen:
                page_info[pid] = (doc, img_p)
        if not page_info:
            continue

        u_schema = set(pq.read_schema(units_path).names)
        if not {"page_id", "box"}.issubset(u_schema):
            continue
        cols = ["page_id", "box"]
        has_uni = "unicode" in u_schema
        if has_uni:
            cols.append("unicode")
        utab = pq.read_table(units_path, columns=cols)
        page_col = utab["page_id"].to_pylist()
        box_col = utab["box"].to_pylist()
        uni_col = utab["unicode"].to_pylist() if has_uni else [None] * len(page_col)

        doc_cands: dict[str, list[tuple[Path, list[int], str]]] = defaultdict(list)
        for pid, box, uni in zip(page_col, box_col, uni_col):
            info = page_info.get(pid)
            if info is None or not isinstance(box, dict):
                continue
            if has_uni and not _is_han_unicode(uni):
                continue
            x0, y0, bw, bh = box.get("x", 0), box.get("y", 0), box.get("w", 0), box.get("h", 0)
            if bw < 16 or bh < 16 or bw > 400 or bh > 400:
                continue
            ratio = bw / max(bh, 1e-3)
            if ratio < 0.45 or ratio > 2.2:
                continue
            doc, img_p = info
            doc_cands[doc].append((img_p, [int(x0), int(y0), int(x0 + bw), int(y0 + bh)], _norm_han(uni)))

        for doc, cands in doc_cands.items():
            if not cands:
                continue
            seen_docs.add(doc)
            # Spread across the book's candidates deterministically
            if len(cands) > per_doc:
                step = len(cands) / per_doc
                picked = [cands[int(i * step)] for i in range(per_doc)]
            else:
                picked = cands
            st = doc_style[doc]
            for img_p, bbox, han in picked:
                crop_key = f"{Path(img_p).stem}|{','.join(str(v) for v in bbox)}"
                by_doc[doc].append(
                    {
                        "kind": "atlas",
                        "page_path": str(img_p),
                        "bbox": bbox,
                        "style": crop_styles.get(crop_key, st),
                        "group_id": doc,
                        "source": f"glyph-atlas/{corpus_name}",
                        "han": han,
                        "split": "atlas",
                    }
                )

    all_extra: list[dict] = []
    # Sort by page_path so page opens are cached sequentially during cropping
    doc_keys = list(by_doc.keys())
    rng.shuffle(doc_keys)
    for d in doc_keys:
        all_extra.extend(by_doc[d])
        if len(all_extra) >= max_extra:
            break
    return all_extra[:max_extra]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atlas-root", type=Path, default=None, help="Optional Glyph Atlas root to sample extra crops")
    parser.add_argument("--extra-per-doc", type=int, default=36)
    parser.add_argument("--pages-per-doc", type=int, default=3)
    parser.add_argument("--max-extra", type=int, default=38000)
    parser.add_argument("--dims", type=int, default=2, choices=(2, 3))
    parser.add_argument("--per-font", type=int, default=0, help="Glyphs rendered from each face in modern-fonts.json")
    parser.add_argument("--cache", type=Path, default=None, help="Keep embeddings and tiles here and reuse them")
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--tile-size", type=int, default=48)
    parser.add_argument("--sheet-cols", type=int, default=42)
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--min-dist", type=float, default=0.22)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    import torch
    import umap
    from sklearn.decomposition import PCA

    from glyph_style.model import StyleClassifier, _softmax
    from glyph_style.preprocess import prepare, tensor

    if args.per_font:
        from modern_fonts import render_item

    bench_dir = args.bench_dir.resolve()
    out_dir = args.out.resolve()
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for old in sheets_dir.glob("sheet_*.webp"):
        old.unlink()

    clf = StyleClassifier(args.model, device=args.device)
    assert clf.backend == "torch", "PyTorch checkpoint (.pt) required for penultimate feature extraction"
    classes = list(clf.classes)
    # Labels are the model classes plus `display`, which the model cannot predict.
    labels = [*classes, "display"] if args.per_font else classes
    class_to_idx = {c: i for i, c in enumerate(labels)}
    splits = ["train", "val", "test", "atlas", "font"]
    split_to_idx = {s: i for i, s in enumerate(splits)}

    items: list[dict] = []
    with (bench_dir / "manifest.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            items.append(
                {
                    "kind": "bench",
                    "img_path": str(bench_dir / r["image"]),
                    "style": r["style"],
                    "group_id": str(r.get("group_id") or ""),
                    "source": str(r.get("source") or ""),
                    "han": _norm_han(r.get("han")),
                    "split": str(r.get("split") or "train"),
                }
            )
    bench_n = len(items)
    print(f"Loaded {bench_n:,} bench-v2 rows", flush=True)

    if args.atlas_root is not None:
        extra = _gather_atlas_samples(
            args.atlas_root.resolve(),
            set(classes),
            per_doc=args.extra_per_doc,
            pages_per_doc=args.pages_per_doc,
            max_extra=args.max_extra,
        )
        print(f"Sampled {len(extra):,} extra crops from Glyph Atlas confirmed books", flush=True)
        items.extend(extra)

    if args.per_font:
        from modern_fonts import modern_font_items

        fonts = modern_font_items(args.per_font)
        print(f"Rendering {len(fonts):,} glyphs from modern typefaces", flush=True)
        items.extend(fonts)

    # Sort atlas items by page_path while extracting so each page image is opened only once!
    # Keep original order index so we can shuffle deterministically into sprite sheets at the end.
    n = len(items)
    print(f"Total crops to embed: {n:,}", flush=True)

    # Group extraction order by page_path for atlas items to avoid reopening huge scan JPEGs
    order = list(range(n))
    order.sort(key=lambda idx: items[idx].get("page_path", ""))

    # Deterministic shuffled slot assignment so sheet_00..sheet_03 already cover the whole map evenly!
    rng = random.Random(42)
    slot_for_item = list(range(n))
    rng.shuffle(slot_for_item)

    tile_size = args.tile_size
    cols = args.sheet_cols
    per_sheet = cols * cols
    num_sheets = math.ceil(n / per_sheet)
    sheet_px = tile_size * cols
    print(
        f"Extracting {clf.size}px embeddings on {clf._device}; "
        f"packing {n:,} tiles ({tile_size}px) into {num_sheets} WebP sheets...",
        flush=True,
    )

    # Pre-allocate compact RGB uint8 buffers for sprite sheets (30 * 2016*2016*3 ~ 365 MB RAM, very fast!)
    sheet_bufs = [np.full((sheet_px, sheet_px, 3), 255, dtype=np.uint8) for _ in range(num_sheets)]
    emb_mat = np.empty((n, 768), dtype=np.float32)
    logits_mat = np.empty((n, len(classes)), dtype=np.float32)

    def item_key(it: dict) -> str:
        if it["kind"] == "bench":
            return it["img_path"]
        if it["kind"] == "font":
            return f"{it['font_path']}|{it['weight']}|{it['char']}"
        return f"{it['page_path']}|{it['bbox']}"

    def put_tile(slot: int, tile: np.ndarray) -> None:
        cell = slot % per_sheet
        cx = (cell % cols) * tile_size
        cy = (cell // cols) * tile_size
        sheet_bufs[slot // per_sheet][cy : cy + tile_size, cx : cx + tile_size] = tile

    cache_file = None
    if args.cache is not None:
        digest = hashlib.sha256(args.model.read_bytes()).hexdigest()[:12]
        cache_file = args.cache / f"latent-{digest}-{tile_size}px.npz"
        if cache_file.is_file():
            with np.load(cache_file) as z:
                where = {k: i for i, k in enumerate(z["keys"].tolist())}
                c_emb, c_log, c_tiles = z["emb"], z["logits"], z["tiles"]
            todo = []
            for idx in order:
                at = where.get(item_key(items[idx]))
                if at is None:
                    todo.append(idx)
                    continue
                slot = slot_for_item[idx]
                emb_mat[slot], logits_mat[slot] = c_emb[at], c_log[at]
                put_tile(slot, c_tiles[at])
            print(f"Reused {n - len(todo):,} cached crops; {len(todo):,} to embed", flush=True)
            order = todo
            del c_emb, c_log, c_tiles

    cached_page_path = ""
    cached_page_img: Image.Image | None = None

    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            batch_idxs = order[start : start + args.batch_size]
            arrays = []
            slots = []
            for idx in batch_idxs:
                it = items[idx]
                slot = slot_for_item[idx]
                slots.append(slot)
                if it["kind"] == "bench":
                    with Image.open(it["img_path"]) as im:
                        crop_img = im.copy()
                elif it["kind"] == "font":
                    crop_img = render_item(it)
                else:
                    pp = it["page_path"]
                    if pp != cached_page_path:
                        if cached_page_img is not None:
                            cached_page_img.close()
                        cached_page_img = Image.open(pp).convert("RGB")
                        cached_page_path = pp
                    x0, y0, x1, y1 = it["bbox"]
                    assert cached_page_img is not None
                    pw, ph = cached_page_img.size
                    crop_img = cached_page_img.crop((max(0, x0), max(0, y0), min(pw, x1), min(ph, y1)))

                tile = _fit_tile(crop_img, tile_size)
                put_tile(slot, np.asarray(tile, dtype=np.uint8))

                arrays.append(
                    tensor(
                        prepare(crop_img, size=clf.size, mode=clf.prepare_mode),
                        mean=clf.mean,
                        std=clf.std,
                    )
                )

            x = torch.as_tensor(np.stack(arrays, axis=0), device=clf._device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(clf._device).startswith("cuda")):
                feats = clf._model.forward_features(x)
                emb = clf._model.forward_head(feats, pre_logits=True)
                logits = clf._model.head.fc(emb) if hasattr(clf._model.head, "fc") else clf._model.forward_head(feats)
            emb_np = emb.float().cpu().numpy()
            log_np = logits.float().cpu().numpy()
            for j, slot in enumerate(slots):
                emb_mat[slot] = emb_np[j]
                logits_mat[slot] = log_np[j]

            if (start // args.batch_size) % 25 == 0:
                print(f"  {min(start + args.batch_size, len(order)):,}/{len(order):,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if cached_page_img is not None:
        cached_page_img.close()

    if cache_file is not None and order:
        tiles = np.empty((n, tile_size, tile_size, 3), dtype=np.uint8)
        for slot in range(n):
            cell = slot % per_sheet
            cx = (cell % cols) * tile_size
            cy = (cell // cols) * tile_size
            tiles[slot] = sheet_bufs[slot // per_sheet][cy : cy + tile_size, cx : cx + tile_size]
        keys = [""] * n
        for idx, slot in enumerate(slot_for_item):
            keys[slot] = item_key(items[idx])
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, keys=np.array(keys), emb=emb_mat, logits=logits_mat, tiles=tiles)
        del tiles

    page = Path(__file__).with_name(f"latent_atlas_{args.dims}d.html")
    shutil.copyfile(page, out_dir / "index.html")

    print(f"Saving {num_sheets} WebP sprite sheets...", flush=True)
    for s_idx, buf in enumerate(sheet_bufs):
        Image.fromarray(buf).save(sheets_dir / f"sheet_{s_idx:02d}.webp", format="WEBP", quality=82, method=4)
    del sheet_bufs

    # Reorder items into slot order so point index == sprite slot index
    slot_items: list[dict | None] = [None] * n
    for idx, slot in enumerate(slot_for_item):
        slot_items[slot] = items[idx]

    probs_mat = _softmax(logits_mat / clf.temperature)
    pred_idx = probs_mat.argmax(axis=1)
    pred_conf = probs_mat.max(axis=1)

    norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
    emb_norm = emb_mat / np.maximum(norms, 1e-8)

    print(f"Running PCA(64) + {args.dims}D UMAP on {emb_norm.shape}...", flush=True)
    t_umap = time.perf_counter()
    emb_pca = PCA(n_components=64, random_state=42).fit_transform(emb_norm).astype(np.float32)
    reducer = umap.UMAP(
        n_components=args.dims,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric="cosine",
        n_jobs=-1,
        n_epochs=220,
    )
    coords = reducer.fit_transform(emb_pca).astype(np.float32)
    print(f"{args.dims}D UMAP done in {time.perf_counter() - t_umap:.1f}s", flush=True)

    # Robust 0.2-99.8% span normalization
    lo = np.percentile(coords, 0.2, axis=0)
    hi = np.percentile(coords, 99.8, axis=0)
    span = max(float(np.max(hi - lo)), 1e-6)
    mid = 0.5 * (lo + hi)
    if args.dims == 3:
        normed = np.clip((coords - mid) / span * 1.9, -1.15, 1.15).astype(np.float32)
    else:
        normed = np.clip(0.5 + (coords - mid) / span * 0.90, 0.01, 0.99).astype(np.float32)

    groups: list[str] = []
    group_map: dict[str, int] = {}
    sources: list[str] = []
    source_map: dict[str, int] = {}
    style_coords: dict[int, list[tuple[float, ...]]] = {i: [] for i in range(len(labels))}

    test_total = 0
    test_correct = 0

    if args.dims == 3:
        # Compact binary points.bin: 16 bytes/point = [float32 x, y, z, uint8 true, pred, split, conf_u8]
        rec_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("true", "u1"), ("pred", "u1"), ("split", "u1"), ("conf", "u1"),
        ])
        bin_arr = np.empty(n, dtype=rec_dtype)
        meta_rows = []
        for slot in range(n):
            row = slot_items[slot]
            assert row is not None
            g = row["group_id"]
            if g not in group_map:
                group_map[g] = len(groups)
                groups.append(g)
            src = row["source"]
            if src not in source_map:
                source_map[src] = len(sources)
                sources.append(src)
            t_idx = class_to_idx.get(row["style"], 0)
            p_idx = int(pred_idx[slot])
            conf_u8 = int(min(255, max(0, round(float(pred_conf[slot]) * 255))))
            sp_idx = split_to_idx.get(row["split"], 0)
            if row["split"] == "test":
                test_total += 1
                if t_idx == p_idx:
                    test_correct += 1
            xv, yv, zv = float(normed[slot, 0]), float(normed[slot, 1]), float(normed[slot, 2])
            bin_arr[slot] = (xv, yv, zv, t_idx, p_idx, sp_idx, conf_u8)
            style_coords[t_idx].append((xv, yv, zv))
            meta_rows.append([row["han"], group_map[g], source_map[src]])

        centroids = []
        for i, cls in enumerate(labels):
            pts = style_coords[i]
            if pts:
                arr = np.array(pts, dtype=np.float32)
                med = np.median(arr, axis=0)
                centroids.append({
                    "style": cls,
                    "x": round(float(med[0]), 4),
                    "y": round(float(med[1]), 4),
                    "z": round(float(med[2]), 4),
                    "count": len(pts),
                })

        bin_arr.tofile(out_dir / "points.bin")
        payload = {
            "meta": {
                "dims": 3,
                "model": f"glyph-style/{args.model.parent.name}",
                "dataset": f"{bench_dir.name} + Glyph Atlas ({len(groups):,} books/fonts)",
                "count": n,
                "embed_dim": int(emb_mat.shape[1]),
                "temperature": round(float(clf.temperature), 4),
                "classes": labels,
                "model_classes": len(classes),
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
            "meta_rows": meta_rows,
        }
        (out_dir / "meta.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        total_sheet_mb = sum(p.stat().st_size for p in sheets_dir.glob("*.webp")) / 1e6
        bin_mb = (out_dir / "points.bin").stat().st_size / 1e6
        meta_mb = (out_dir / "meta.json").stat().st_size / 1e6
        print(
            f"Done in {time.perf_counter() - t0:.1f}s! 3D count={n:,}, books={len(groups):,}, "
            f"points.bin={bin_mb:.2f} MB, meta.json={meta_mb:.2f} MB, {num_sheets} sheets={total_sheet_mb:.2f} MB",
            flush=True,
        )
        return

    points = []
    for slot in range(n):
        row = slot_items[slot]
        assert row is not None
        g = row["group_id"]
        if g not in group_map:
            group_map[g] = len(groups)
            groups.append(g)
        src = row["source"]
        if src not in source_map:
            source_map[src] = len(sources)
            sources.append(src)
        t_idx = class_to_idx.get(row["style"], -1)
        p_idx = int(pred_idx[slot])
        conf_int = int(round(float(pred_conf[slot]) * 1000))
        sp_idx = split_to_idx.get(row["split"], 0)
        if row["split"] == "test":
            test_total += 1
            if t_idx == p_idx:
                test_correct += 1
        x_val = round(float(normed[slot, 0]), 5)
        y_val = round(float(normed[slot, 1]), 5)
        if t_idx >= 0:
            style_coords[t_idx].append((x_val, y_val))
        points.append([x_val, y_val, t_idx, p_idx, conf_int, sp_idx, row["han"], group_map[g], source_map[src]])

    centroids = []
    for i, cls in enumerate(labels):
        pts = style_coords[i]
        if pts:
            xs = sorted(p[0] for p in pts)
            ys = sorted(p[1] for p in pts)
            centroids.append(
                {"style": cls, "x": round(xs[len(xs) // 2], 4), "y": round(ys[len(ys) // 2], 4), "count": len(pts)}
            )

    payload = {
        "meta": {
            "model": f"glyph-style/{args.model.parent.name}",
            "dataset": f"{bench_dir.name} + Glyph Atlas ({len(groups):,} books/fonts)",
            "count": n,
            "embed_dim": int(emb_mat.shape[1]),
            "temperature": round(float(clf.temperature), 4),
            "classes": labels,
                "model_classes": len(classes),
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
        f"Done in {time.perf_counter() - t0:.1f}s! count={n:,}, books={len(groups):,}, "
        f"data.json={data_mb:.2f} MB, {num_sheets} sheets={total_sheet_mb:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
