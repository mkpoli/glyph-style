"""Build a self-contained, open-licence, group-disjoint `glyph-style` benchmark & training bundle.

Combines:
1. Clean Han crops sampled from confirmed open-licence books in `glyph-atlas/data/vocab/document-styles.yaml`
2. Optional local benchmark seeds (`open-fonts-v0`, `woodblock-v0`)

Every crop is assigned to `train` / `val` / `test` strictly by `group_id` (`document_id` or `font_family`)
so no book, edition, or typeface leaks across splits. Outputs:
- `images/<id>.png` (normalised grayscale crops, max edge 224px)
- `manifest.jsonl` (`id`, `image`, `style`, `split`, `group_id`, `source`, `license`, `han`)
- `stats.json` (counts per split and class)
- `DATASET_CARD.md` (ready for Hugging Face Datasets or GitHub Releases)
- Optional `--tarball <path>.tar.gz` for one-file distribution.
"""
# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from benchmarks.batch_predict_atlas import (
    _is_clean_crop,
    _is_han_unicode,
    _rank,
    crop_box,
    find_cached_page,
    load_image_index,
)

# Open-licence corpus allowlist (PD / CC0 / CC BY / CC BY-SA / Public Domain scans)
OPEN_CORPUS_LICENSES: dict[str, str] = {
    "codh-full": "CC BY-SA 4.0 (CODH / National Institute of Japanese Literature)",
    "codh-tensho": "CC BY-SA 4.0 (CODH Tensho)",
    "codh-omt": "CC BY-SA 4.0 (CODH OMT)",
    "hng": "CC BY-SA 4.0 (HNG)",
    "honkoku": "CC BY-SA 4.0 (Honkoku)",
    "ndl": "Public Domain (National Diet Library Japan)",
    "guangyun-song": "Public Domain",
    "guangyun-chongxiu": "Public Domain",
    "guangyun-jusong": "Public Domain",
    "guangyun-naj": "Public Domain",
    "guangyun-siku": "Public Domain",
    "guangyun-shaoxing": "Public Domain",
    "jiyun-song": "Public Domain",
    "jiyun-tianyige": "Public Domain",
    "jiyun-wul": "Public Domain",
    "longkan-goryeo": "Public Domain",
    "longkan-koten": "Public Domain",
    "longkan-nlk": "Public Domain",
    "longkan-npm": "Public Domain",
    "longkan-shanghai": "Public Domain",
    "longkan-song": "Public Domain",
    "yunhui-ncl": "Public Domain",
    "yunhui-zhsy": "Public Domain",
    "wuyin-jiyun-jin": "Public Domain",
    "wuyin-jiyun-ming": "Public Domain",
    "wuyin-jiyun-yuan": "Public Domain",
    "jiyun-qing": "Public Domain",
    "yayu-zilanguan": "Public Domain",
    "kangxi-zidian-wul": "Public Domain (Waseda University Library)",
    "kangxi-zidian-nlk": "Public Domain (National Library of Korea)",
    "kangxi-zidian-nlk2": "Public Domain (National Library of Korea)",
    "leipian-naj": "Public Domain (National Archives of Japan)",
    "leipian-zhsy": "Public Domain",
    "leipian-guangxu": "Public Domain",
    "leipian-qing": "Public Domain",
    "yupian-yuan": "Public Domain",
    "yupian-zecuntang-v2": "Public Domain",
    "yupian-jin": "Public Domain",
    "yupian-ncl-yuansha": "Public Domain (National Central Library)",
    "yupian-ming": "Public Domain",
    "yupian-quanbu": "Public Domain",
    "zihui-edo": "Public Domain",
    "zhengzitong-hyl": "Public Domain (Harvard-Yenching Library)",
    "hongwu-zhengyun-commons": "Public Domain (Wikimedia Commons)",
    "npm-hanshitie": "Public Domain (National Palace Museum)",
    "npm-jiuchenggong": "Public Domain (National Palace Museum)",
    "npm-jizhi-wengao": "Public Domain (National Palace Museum)",
    "npm-kuaixue-shiqing": "Public Domain (National Palace Museum)",
    "npm-shupu": "Public Domain (National Palace Museum)",
    "npm-zixutie": "Public Domain (National Palace Museum)",
}

TARGET_STYLES = frozenset({"regular", "running", "cursive", "clerical", "seal", "ming", "gothic", "fangsong"})


def assign_group_splits(
    groups_by_style: dict[str, list[str]],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
) -> dict[str, str]:
    """Deterministically assign every group_id to train / val / test, stratified by style."""
    assignment: dict[str, str] = {}
    for style, raw_groups in sorted(groups_by_style.items()):
        groups = sorted(set(raw_groups), key=lambda g: _rank(f"{style}:{g}"))
        n = len(groups)
        if n <= 2:
            for g in groups:
                assignment[g] = "train"
            continue
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio)) if n >= 4 else 0
        for idx, g in enumerate(groups):
            if idx < n_test:
                assignment[g] = "test"
            elif idx < n_test + n_val:
                assignment[g] = "val"
            else:
                assignment[g] = "train"
    return assignment


def render_dataset_card(name: str, stats: dict) -> str:
    rows = []
    for cls, splits in sorted(stats["by_class_split"].items()):
        tr = splits.get("train", 0)
        va = splits.get("val", 0)
        te = splits.get("test", 0)
        rows.append(f"| `{cls}` | {tr:,} | {va:,} | {te:,} | {tr + va + te:,} |")
    table = "\n".join(rows)
    return f"""---
license: cc-by-sa-4.0
task_categories:
  - image-classification
language:
  - zh
  - ja
  - ko
tags:
  - cjk
  - calligraphy
  - typography
  - paleography
  - glyph-style
---

# {name}

Open-licence, group-disjoint CJK script & typeface style benchmark built from confirmed historical editions in [Glyph Atlas](https://glyphatlas.org) and open-licence typefaces for [glyph-style](https://github.com/mkpoli/glyph-style).

- **Build date:** {date.today().isoformat()}
- **Total crops:** {stats['total']:,} (`train` {stats['by_split'].get('train', 0):,} · `val` {stats['by_split'].get('val', 0):,} · `test` {stats['by_split'].get('test', 0):,})
- **Unique groups (books / font families):** {stats['groups']:,} (zero group overlap across splits)

## Class Distribution

| Style | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
{table}

## Format

- `images/<id>.png`: grayscale glyph crops (max edge 224px).
- `manifest.jsonl`: one JSON record per crop (`id`, `image`, `style`, `split`, `group_id`, `source`, `license`, `han`).
- Evaluate predictions with `uv run python benchmarks/score.py --manifest manifest.jsonl --predictions preds.jsonl --split test`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="glyph-style-bench-v1")
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-doc", type=int, default=24, help="Max clean Han crops per confirmed book")
    parser.add_argument("--max-edge", type=int, default=224, help="Max crop edge in px")
    parser.add_argument("--include-seed", type=Path, action="append", default=[], help="Extra local seed dirs (e.g. benchmarks/open-fonts-v0)")
    parser.add_argument("--overrides", type=Path, help="Optional overrides.json from reeval_bench.py to apply crop-level corrections & exclusions")
    parser.add_argument("--tarball", type=Path, help="Optional .tar.gz archive output path")
    args = parser.parse_args()

    overrides: dict[str, str] = {}
    if args.overrides and args.overrides.is_file():
        ov_payload = json.loads(args.overrides.read_text(encoding="utf-8"))
        overrides = dict(ov_payload.get("overrides") or {})

    import pyarrow.parquet as pq
    import yaml
    from PIL import Image

    atlas_root = args.atlas_root.resolve()
    out_dir = args.out.resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    confirmed_docs = yaml.safe_load(
        (atlas_root / "data/vocab/document-styles.yaml").read_text(encoding="utf-8")
    )["documents"]
    image_index = load_image_index(atlas_root)

    # 1. Collect candidate crops per confirmed open-licence document
    by_doc_pages: dict[str, dict[str, list[tuple[str, dict, str]]]] = defaultdict(lambda: defaultdict(list))
    doc_corpus: dict[str, str] = {}
    for corpus_name in sorted(OPEN_CORPUS_LICENSES):
        units_path = atlas_root / "work" / corpus_name / "units.parquet"
        pages_path = atlas_root / "work" / corpus_name / "pages.parquet"
        if not units_path.is_file() or not pages_path.is_file():
            continue
        pages_tbl = pq.read_table(pages_path, columns=["id", "document_id", "image"])
        page_info: dict[str, tuple[str, str]] = {}
        for pid, did, url in zip(
            pages_tbl["id"].to_pylist(),
            pages_tbl["document_id"].to_pylist(),
            pages_tbl["image"].to_pylist(),
            strict=True,
        ):
            if pid and url and url in image_index:
                page_info[pid] = (did or corpus_name, url)

        u_schema = set(pq.read_schema(units_path).names)
        u_cols = ["id", "document_id", "page_id", "box", "script"] + (["unicode"] if "unicode" in u_schema else [])
        units_tbl = pq.read_table(units_path, columns=u_cols)
        u_codes = units_tbl["unicode"].to_pylist() if "unicode" in u_schema else [None] * units_tbl.num_rows
        for uid, did, pid, box, script, ucode in zip(
            units_tbl["id"].to_pylist(),
            units_tbl["document_id"].to_pylist(),
            units_tbl["page_id"].to_pylist(),
            units_tbl["box"].to_pylist(),
            units_tbl["script"].to_pylist(),
            u_codes,
            strict=True,
        ):
            if pid not in page_info or script != "han" or not box:
                continue
            if not _is_han_unicode(ucode):
                continue
            p_doc, url = page_info[pid]
            doc_id = did or p_doc
            entry = confirmed_docs.get(doc_id)
            if not entry or entry.get("style") not in TARGET_STYLES:
                continue
            doc_corpus.setdefault(doc_id, corpus_name)
            by_doc_pages[doc_id][url].append((uid, box, str(ucode or "")))

    records: list[dict] = []
    page_cache: dict[str, Image.Image] = {}
    try:
        for doc_id in sorted(by_doc_pages.keys()):
            style = confirmed_docs[doc_id]["style"]
            corpus_name = doc_corpus[doc_id]
            lic = OPEN_CORPUS_LICENSES[corpus_name]
            pages_map = by_doc_pages[doc_id]
            urls = sorted(pages_map.keys())
            step = max(1.0, len(urls) / 6.0)
            chosen = [urls[min(len(urls) - 1, int(i * step))] for i in range(min(6, len(urls)))]
            taken = 0
            for url in chosen:
                if taken >= args.per_doc:
                    break
                if url not in page_cache:
                    p = find_cached_page(atlas_root, image_index[url])
                    if p is None:
                        continue
                    try:
                        if len(page_cache) >= 8:
                            for opened in page_cache.values():
                                opened.close()
                            page_cache.clear()
                        page_cache[url] = Image.open(p)
                        page_cache[url].load()
                    except OSError:
                        continue
                cands = sorted(pages_map[url], key=lambda x: _rank(x[0]))
                per_page = max(4, (args.per_doc + len(chosen) - 1) // len(chosen))
                here = 0
                for uid, box, ucode in cands:
                    if taken >= args.per_doc or here >= per_page:
                        break
                    im = crop_box(page_cache[url], box, max_edge=args.max_edge)
                    if im is None or not _is_clean_crop(im):
                        continue
                    sample_id = "ga_" + hashlib.sha1(f"{doc_id}:{uid}".encode()).hexdigest()[:12]
                    rel_img = f"images/{sample_id}.png"
                    im.convert("L").save(out_dir / rel_img, format="PNG", optimize=True)
                    records.append(
                        {
                            "id": sample_id,
                            "image": rel_img,
                            "style": style,
                            "group_id": doc_id,
                            "source": f"glyph-atlas/{corpus_name}",
                            "license": lic,
                            "han": ucode,
                        }
                    )
                    taken += 1
                    here += 1
    finally:
        for opened in page_cache.values():
            opened.close()

    # 2. Include optional local seed directories (e.g. open-fonts-v0, woodblock-v0)
    for seed_dir in args.include_seed:
        manifest_p = seed_dir / "manifest.jsonl"
        if not manifest_p.is_file():
            continue
        for line in manifest_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            raw_style = str(row.get("style") or row.get("coarse_style") or "").split("/", 1)[0]
            if raw_style not in TARGET_STYLES:
                continue
            src_img = seed_dir / str(row.get("image") or row.get("path") or "")
            if not src_img.is_file():
                continue
            sample_id = f"{seed_dir.name}_{row.get('id') or src_img.stem}"
            rel_img = f"images/{sample_id}.png"
            shutil.copy2(src_img, out_dir / rel_img)
            records.append(
                {
                    "id": sample_id,
                    "image": rel_img,
                    "style": raw_style,
                    "group_id": str(row.get("group_id") or row.get("document_id") or row.get("font") or seed_dir.name),
                    "source": seed_dir.name,
                    "license": str(row.get("license") or row.get("licence") or "SIL OFL / Open"),
                    "han": str(row.get("han") or row.get("char") or ""),
                }
            )

    # 3. Apply crop-level human overrides (corrections & bad-crop exclusions)
    applied_changes = 0
    applied_exclusions = 0
    if overrides:
        filtered_records: list[dict] = []
        for rec in records:
            cid = rec["id"]
            if cid in overrides:
                lbl = overrides[cid]
                if lbl == "exclude":
                    applied_exclusions += 1
                    continue
                if lbl in TARGET_STYLES:
                    if lbl != rec["style"]:
                        applied_changes += 1
                    rec["style"] = lbl
                    rec["reviewed"] = "crop-verified"
            filtered_records.append(rec)
        records = filtered_records

    # 4. Assign strict group-disjoint splits
    groups_by_style: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        groups_by_style[rec["style"]].append(rec["group_id"])
    split_map = assign_group_splits(groups_by_style)

    by_split: Counter[str] = Counter()
    by_class_split: dict[str, Counter[str]] = defaultdict(Counter)
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for rec in records:
            rec["split"] = split_map[rec["group_id"]]
            by_split[rec["split"]] += 1
            by_class_split[rec["style"]][rec["split"]] += 1
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "name": args.name,
        "total": len(records),
        "groups": len(split_map),
        "crop_verified_changes": applied_changes,
        "crop_verified_exclusions": applied_exclusions,
        "by_split": dict(by_split),
        "by_class_split": {k: dict(v) for k, v in sorted(by_class_split.items())},
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "DATASET_CARD.md").write_text(render_dataset_card(args.name, stats), encoding="utf-8")

    if args.tarball:
        args.tarball.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.tarball, "w:gz") as tar:
            tar.add(out_dir, arcname=args.name)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
