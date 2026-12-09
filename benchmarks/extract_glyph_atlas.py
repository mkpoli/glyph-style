"""Deterministically extract a seed style benchmark from a local `glyph-atlas` checkout.

Sources (explicitly allow-listed with licence and attribution):
- `hng` and `codh-full`: documents with human-confirmed styles in `data/vocab/document-styles.yaml`
  (`regular`, `running`, `cursive`).
- `codh-tensho`: units with unit-level `style == "seal"` (`seal`).

Reads Parquet tables and local image caches directly (no network requests, no full-tree scans).
Every document (`group_id`) is assigned wholly to `train`, `val`, or `test` stratified by
`(style, corpus)` so multi-corpus styles appear across splits without document leakage.

Run using `glyph-atlas`'s Python environment:

    uv --directory ../glyph-atlas run python ../glyph-style/benchmarks/extract_glyph_atlas.py \
      --atlas-root ../glyph-atlas \
      --out ../glyph-style/benchmarks/glyph-atlas-v0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from PIL import Image

CORPUS_META: dict[str, dict[str, str]] = {
    "hng": {
        "licence": "CC BY-SA 4.0",
        "attribution": "漢字字体規範史データセット (HNG)",
        "rendition": "scan",
    },
    "codh-full": {
        "licence": "CC BY-SA 4.0",
        "attribution": "日本古典籍くずし字データセット (国文研・CODH)",
        "rendition": "scan",
    },
    "codh-tensho": {
        "licence": "CC BY-SA 4.0",
        "attribution": "CODH 篆書データセット (国文研・CODH)",
        "rendition": "scan",
    },
}

VALID_COARSE = frozenset(
    {"oracle", "bronze", "seal", "clerical", "regular", "running", "cursive", "fangsong", "ming", "gothic"}
)
CROP_PADDING = 0.08


def _rank(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _char_from_codepoint(codepoint: str | None, fallback: str | None) -> str:
    if codepoint and codepoint.startswith("U+"):
        try:
            return chr(int(codepoint[2:], 16))
        except ValueError:
            pass
    return fallback or ""


def _require_corpus_meta(corpus_name: str) -> dict[str, str]:
    if corpus_name not in CORPUS_META:
        known = ", ".join(sorted(CORPUS_META))
        raise SystemExit(
            f"unknown corpus {corpus_name!r}: no verified licence entry in CORPUS_META (known: {known})"
        )
    return CORPUS_META[corpus_name]


def assign_splits(doc_keys: dict[str, tuple[str, str]]) -> dict[str, str]:
    """Assign each document_id to `train`, `val`, or `test`, stratified by `(style, corpus)`."""
    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    for doc_id, stratum in doc_keys.items():
        by_stratum[stratum].append(doc_id)

    assigned: dict[str, str] = {}
    for _stratum, docs in sorted(by_stratum.items()):
        ordered = sorted(docs, key=_rank)
        n = len(ordered)
        if n == 1:
            assigned[ordered[0]] = "test"
            continue
        if n == 2:
            assigned[ordered[0]] = "test"
            assigned[ordered[1]] = "train"
            continue
        n_test = max(1, round(n * 0.25))
        n_val = max(1, round(n * 0.15))
        if n_test + n_val >= n:
            n_val = max(1, n - n_test - 1)
        for doc_id in ordered[:n_test]:
            assigned[doc_id] = "test"
        for doc_id in ordered[n_test : n_test + n_val]:
            assigned[doc_id] = "val"
        for doc_id in ordered[n_test + n_val :]:
            assigned[doc_id] = "train"
    return assigned


def load_image_index(atlas_root: Path) -> dict[str, str]:
    """Map page URL / IIIF service base -> sha256 from `cache/images/index.parquet`."""
    idx_path = atlas_root / "cache/images/index.parquet"
    if not idx_path.is_file():
        return {}
    table = pq.read_table(idx_path, columns=["url", "service", "sha256", "superseded_by"])
    mapping: dict[str, str] = {}
    for url, service, sha, sup in zip(
        table["url"].to_pylist(),
        table["service"].to_pylist(),
        table["sha256"].to_pylist(),
        table["superseded_by"].to_pylist(),
        strict=True,
    ):
        if sup or not sha:
            continue
        if url:
            mapping[url] = sha
        if service and service not in mapping:
            mapping[service] = sha
    return mapping


def find_cached_page(atlas_root: Path, sha256: str) -> Path | None:
    bucket = atlas_root / "cache/images" / sha256[:2]
    if not bucket.is_dir():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"):
        candidate = bucket / f"{sha256}{ext}"
        if candidate.is_file():
            return candidate
    matches = list(bucket.glob(f"{sha256}.*"))
    return matches[0] if matches else None


def crop_box(page_img: Image.Image, box: dict, *, max_edge: int = 384) -> Image.Image | None:
    x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
    if w <= 1 or h <= 1:
        return None
    pad = max(w, h) * CROP_PADDING
    left = max(0, int(round(x - pad)))
    top = max(0, int(round(y - pad)))
    right = min(page_img.width, int(round(x + w + pad)))
    bottom = min(page_img.height, int(round(y + h + pad)))
    if right <= left or bottom <= top:
        return None
    crop = page_img.crop((left, top, right, bottom))
    if max(crop.size) > max_edge:
        crop.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return crop


def extract_hng(
    atlas_root: Path,
    confirmed: dict[str, dict],
    *,
    per_doc: int,
    max_per_class: int,
    class_counts: Counter,
    out_dir: Path,
) -> list[dict]:
    meta = _require_corpus_meta("hng")
    units_path = atlas_root / "work/hng/units.parquet"
    hng_root = atlas_root / "cache/hng-basic-data"
    if not units_path.is_file() or not hng_root.exists():
        return []
    table = pq.read_table(
        units_path,
        columns=["id", "document_id", "crop", "script", "unicode", "text_source"],
    )
    by_doc: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for uid, doc_id, crop_url, script, code, text in zip(
        table["id"].to_pylist(),
        table["document_id"].to_pylist(),
        table["crop"].to_pylist(),
        table["script"].to_pylist(),
        table["unicode"].to_pylist(),
        table["text_source"].to_pylist(),
        strict=True,
    ):
        if script != "han" or not crop_url or doc_id not in confirmed:
            continue
        style_name = confirmed[doc_id]["style"]
        if style_name not in VALID_COARSE:
            continue
        char = _char_from_codepoint(code, text)
        by_doc[(style_name, doc_id)].append({"id": uid, "crop": crop_url, "char": char, "han": char})

    records: list[dict] = []
    for style_name, doc_id in sorted(by_doc, key=lambda p: (p[0], _rank(p[1]))):
        if class_counts[style_name] >= max_per_class:
            continue
        items = sorted(by_doc[(style_name, doc_id)], key=lambda r: _rank(r["id"]))
        taken = 0
        for item in items:
            if taken >= per_doc or class_counts[style_name] >= max_per_class:
                break
            url = item["crop"]
            parts = url.split("/hng-basic-data/", 1)
            if len(parts) != 2 or "/" not in parts[1]:
                continue
            rel = urllib.parse.unquote(parts[1].split("/", 1)[1])
            src_path = hng_root / rel
            if not src_path.is_file():
                continue
            rel_img = f"crops/hng/{_rank(item['id'])[:16]}.png"
            dst_path = out_dir / rel_img
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with Image.open(src_path) as im:
                    im.convert("L").save(dst_path, format="PNG")
            except OSError:
                continue
            records.append(
                {
                    "id": item["id"],
                    "image": rel_img,
                    "style": style_name,
                    "group_id": doc_id,
                    "character": item["char"],
                    "han": item["han"],
                    "document_id": doc_id,
                    "corpus": "hng",
                    "rendition": meta["rendition"],
                    "source_url": url,
                    "sha256": _file_sha256(dst_path),
                    "attribution": meta["attribution"],
                    "licence": meta["licence"],
                    "label_source": "document-confirmed",
                }
            )
            taken += 1
            class_counts[style_name] += 1
    return records


def extract_page_corpus(
    atlas_root: Path,
    corpus_name: str,
    confirmed: dict[str, dict],
    image_index: dict[str, str],
    *,
    per_doc: int,
    max_per_class: int,
    class_counts: Counter,
    out_dir: Path,
) -> list[dict]:
    meta = _require_corpus_meta(corpus_name)
    units_path = atlas_root / "work" / corpus_name / "units.parquet"
    pages_path = atlas_root / "work" / corpus_name / "pages.parquet"
    if not units_path.is_file() or not pages_path.is_file():
        return []

    pages_tbl = pq.read_table(pages_path, columns=["id", "document_id", "image"])
    page_info: dict[str, tuple[str, str]] = {}
    for pid, did, img_url in zip(
        pages_tbl["id"].to_pylist(),
        pages_tbl["document_id"].to_pylist(),
        pages_tbl["image"].to_pylist(),
        strict=True,
    ):
        if pid and img_url:
            page_info[pid] = (did or "", img_url)

    units_tbl = pq.read_table(
        units_path,
        columns=["id", "document_id", "page_id", "box", "script", "style", "unicode", "text_source"],
    )
    by_doc: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for uid, doc_id, page_id, box, script, u_style, code, text in zip(
        units_tbl["id"].to_pylist(),
        units_tbl["document_id"].to_pylist(),
        units_tbl["page_id"].to_pylist(),
        units_tbl["box"].to_pylist(),
        units_tbl["script"].to_pylist(),
        units_tbl["style"].to_pylist(),
        units_tbl["unicode"].to_pylist(),
        units_tbl["text_source"].to_pylist(),
        strict=True,
    ):
        if not box or page_id not in page_info:
            continue
        p_doc, img_url = page_info[page_id]
        resolved_doc = doc_id or p_doc
        if img_url not in image_index:
            continue
        if corpus_name == "codh-tensho":
            if u_style != "seal":
                continue
            style_name = "seal"
            label_source = "unit-verified"
            char = _char_from_codepoint(code, text)
            han = text or ""
        else:
            if script != "han" or resolved_doc not in confirmed:
                continue
            style_name = confirmed[resolved_doc]["style"]
            if style_name not in VALID_COARSE:
                continue
            label_source = "document-confirmed"
            char = _char_from_codepoint(code, text)
            han = char
        by_doc[(style_name, resolved_doc)].append(
            {
                "id": uid,
                "page_url": img_url,
                "box": box,
                "char": char,
                "han": han,
                "label_source": label_source,
            }
        )

    records: list[dict] = []
    page_cache: dict[str, Image.Image] = {}
    try:
        for style_name, doc_id in sorted(by_doc, key=lambda p: (p[0], _rank(p[1]))):
            if class_counts[style_name] >= max_per_class:
                continue
            items = sorted(by_doc[(style_name, doc_id)], key=lambda r: _rank(r["id"]))
            taken = 0
            for item in items:
                if taken >= per_doc or class_counts[style_name] >= max_per_class:
                    break
                url = item["page_url"]
                if url not in page_cache:
                    page_path = find_cached_page(atlas_root, image_index[url])
                    if page_path is None:
                        continue
                    try:
                        if len(page_cache) >= 8:
                            for opened in page_cache.values():
                                opened.close()
                            page_cache.clear()
                        page_cache[url] = Image.open(page_path)
                        page_cache[url].load()
                    except OSError:
                        continue
                cropped = crop_box(page_cache[url], item["box"])
                if cropped is None:
                    continue
                rel_img = f"crops/{corpus_name}/{_rank(item['id'])[:16]}.png"
                dst_path = out_dir / rel_img
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                cropped.save(dst_path, format="PNG")
                records.append(
                    {
                        "id": item["id"],
                        "image": rel_img,
                        "style": style_name,
                        "group_id": doc_id,
                        "character": item["char"],
                        "han": item["han"],
                        "document_id": doc_id,
                        "corpus": corpus_name,
                        "rendition": meta["rendition"],
                        "source_url": url,
                        "region_box": {
                            "x": int(item["box"]["x"]),
                            "y": int(item["box"]["y"]),
                            "w": int(item["box"]["w"]),
                            "h": int(item["box"]["h"]),
                        },
                        "sha256": _file_sha256(dst_path),
                        "attribution": meta["attribution"],
                        "licence": meta["licence"],
                        "label_source": item["label_source"],
                    }
                )
                taken += 1
                class_counts[style_name] += 1
    finally:
        for opened in page_cache.values():
            opened.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--atlas-root", type=Path, required=True, help="Path to local glyph-atlas checkout")
    parser.add_argument("--out", type=Path, required=True, help="Output benchmark directory")
    parser.add_argument("--per-doc", type=int, default=12, help="Max crops sampled per document")
    parser.add_argument("--max-per-class", type=int, default=120, help="Max crops sampled per coarse class")
    parser.add_argument(
        "--corpora",
        nargs="+",
        default=["codh-tensho", "codh-full", "hng"],
        help="Corpora to sample from (default: codh-tensho codh-full hng)",
    )
    args = parser.parse_args()

    for corpus_name in args.corpora:
        _require_corpus_meta(corpus_name)

    atlas_root = args.atlas_root.resolve()
    confirmed = yaml.safe_load(
        (atlas_root / "data/vocab/document-styles.yaml").read_text(encoding="utf-8")
    )["documents"]
    image_index = load_image_index(atlas_root)

    out_dir = args.out.resolve()
    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    class_counts: Counter = Counter()
    for corpus_name in args.corpora:
        if corpus_name == "hng":
            extracted = extract_hng(
                atlas_root,
                confirmed,
                per_doc=args.per_doc,
                max_per_class=args.max_per_class,
                class_counts=class_counts,
                out_dir=out_dir,
            )
        else:
            extracted = extract_page_corpus(
                atlas_root,
                corpus_name,
                confirmed,
                image_index,
                per_doc=args.per_doc,
                max_per_class=args.max_per_class,
                class_counts=class_counts,
                out_dir=out_dir,
            )
        all_records.extend(extracted)

    doc_keys = {rec["group_id"]: (rec["style"], rec["corpus"]) for rec in all_records}
    splits = assign_splits(doc_keys)
    for rec in all_records:
        rec["split"] = splits[rec["group_id"]]

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for rec in all_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_samples": len(all_records),
        "total_groups": len(doc_keys),
        "by_style": dict(sorted(Counter(r["style"] for r in all_records).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in all_records).items())),
        "by_corpus": dict(sorted(Counter(r["corpus"] for r in all_records).items())),
        "by_style_and_split": {
            style_name: dict(
                sorted(Counter(r["split"] for r in all_records if r["style"] == style_name).items())
            )
            for style_name in sorted({r["style"] for r in all_records})
        },
        "test_by_style_and_corpus": {
            style_name: dict(
                sorted(
                    Counter(
                        r["corpus"]
                        for r in all_records
                        if r["split"] == "test" and r["style"] == style_name
                    ).items()
                )
            )
            for style_name in sorted({r["style"] for r in all_records})
        },
        "groups_per_style": dict(sorted(Counter(k[0] for k in doc_keys.values()).items())),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
