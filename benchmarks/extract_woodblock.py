"""Extract an unassessed historical woodblock crop batch from `glyph-atlas` for blind human annotation.

Targets classic woodblock editions to cover the `regular/woodblock` vs. `ming/old` boundary:
- `kangxi-zidian-wul`: Kangxi Zidian (Waseda University Library, Qing woodblock old-style Ming)
- `guangyun-song`: Song-edition Guangyun (NDL, woodblock regular)
- `yupian-yuan`: Yuan-edition Yupian (Yuansha Shuyuan, woodblock regular)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

WOODBLOCK_META: dict[str, dict[str, str]] = {
    "kangxi-zidian-wul": {
        "licence": "Public Domain",
        "attribution": "康熙字典 (早稲田大学図書館 / WUL)",
        "production": "printed/woodblock",
        "rendition": "scan",
    },
    "guangyun-song": {
        "licence": "Public Domain",
        "attribution": "大宋重修廣韻 (国立国会図書館 / NDL)",
        "production": "printed/woodblock",
        "rendition": "scan",
    },
    "yupian-yuan": {
        "licence": "Public Domain",
        "attribution": "大廣益會玉篇・元延祐二年圓沙書院刻本 (Wikimedia Commons)",
        "production": "printed/woodblock",
        "rendition": "scan",
    },
}


def _rank(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()


def _char_from_codepoint(codepoint: str | None, fallback: str | None) -> str:
    if codepoint and codepoint.startswith("U+"):
        try:
            return chr(int(codepoint[2:], 16))
        except ValueError:
            pass
    return fallback or ""


def load_image_index(atlas_root: Path) -> dict[str, str]:
    table = pq.read_table(
        atlas_root / "cache/images/index.parquet",
        columns=["url", "service", "sha256", "superseded_by"],
    )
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
    pad = max(w, h) * 0.08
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-corpus", type=int, default=50)
    args = parser.parse_args()

    atlas_root = args.atlas_root.resolve()
    out_dir = args.out.resolve()
    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_index = load_image_index(atlas_root)
    records: list[dict] = []

    for corpus_name, meta in WOODBLOCK_META.items():
        pages_tbl = pq.read_table(
            atlas_root / "work" / corpus_name / "pages.parquet",
            columns=["id", "document_id", "image"],
        )
        page_info = {
            pid: (did or corpus_name, url)
            for pid, did, url in zip(
                pages_tbl["id"].to_pylist(),
                pages_tbl["document_id"].to_pylist(),
                pages_tbl["image"].to_pylist(),
                strict=True,
            )
            if pid and url and url in image_index
        }
        units_tbl = pq.read_table(
            atlas_root / "work" / corpus_name / "units.parquet",
            columns=["id", "document_id", "page_id", "box", "script", "unicode", "text_source"],
        )
        candidates = []
        for uid, did, pid, box, script, code, text in zip(
            units_tbl["id"].to_pylist(),
            units_tbl["document_id"].to_pylist(),
            units_tbl["page_id"].to_pylist(),
            units_tbl["box"].to_pylist(),
            units_tbl["script"].to_pylist(),
            units_tbl["unicode"].to_pylist(),
            units_tbl["text_source"].to_pylist(),
            strict=True,
        ):
            if script != "han" or not box or pid not in page_info:
                continue
            p_doc, url = page_info[pid]
            char = _char_from_codepoint(code, text)
            candidates.append(
                {
                    "id": uid,
                    "doc_id": did or p_doc,
                    "url": url,
                    "box": box,
                    "char": char,
                }
            )
        candidates.sort(key=lambda r: _rank(r["id"]))
        page_cache: dict[str, Image.Image] = {}
        taken = 0
        try:
            for item in candidates:
                if taken >= args.per_corpus:
                    break
                url = item["url"]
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
                dst = out_dir / rel_img
                dst.parent.mkdir(parents=True, exist_ok=True)
                cropped.save(dst, format="PNG")
                records.append(
                    {
                        "id": item["id"],
                        "image": rel_img,
                        "style": "unassessed",
                        "group_id": item["doc_id"],
                        "character": item["char"],
                        "han": item["char"],
                        "document_id": item["doc_id"],
                        "corpus": corpus_name,
                        "production": meta["production"],
                        "rendition": meta["rendition"],
                        "source_url": url,
                        "region_box": {
                            "x": int(item["box"]["x"]),
                            "y": int(item["box"]["y"]),
                            "w": int(item["box"]["w"]),
                            "h": int(item["box"]["h"]),
                        },
                        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                        "attribution": meta["attribution"],
                        "licence": meta["licence"],
                        "label_source": "unassessed",
                    }
                )
                taken += 1
        finally:
            for opened in page_cache.values():
                opened.close()

    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats = {
        "total_samples": len(records),
        "by_corpus": dict(sorted(Counter(r["corpus"] for r in records).items())),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
