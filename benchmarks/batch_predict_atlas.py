"""GPU batch style predictor & 1-click book-level contact sheet generator for `glyph-atlas`.

Samples up to `--per-doc` Han crops per unassessed document directly from `work/<corpus>/*.parquet`
and `cache/images/index.parquet`, runs a calibrated `glyph-style` checkpoint (`.pt` on CUDA or
`.onnx`), aggregates per-document style agreement, and writes:
- `proposals.jsonl`: per-document predicted style, share, mean confidence, and crop counts
- `book-review.html`: 1-click contact sheet emitting YAML ready for `data/vocab/document-styles.yaml`
  (followed by `scripts/atlas3/styles.py` + `scripts/atlas3/publish.py --approve-styles N`).
"""
# ruff: noqa: E501
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

from glyph_style.model import StyleClassifier
from glyph_style.preprocess import otsu
from glyph_style.taxonomy import default_taxonomy


def _rank(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()


def _is_han_unicode(value: str | None) -> bool:
    """Return True if a `U+XXXX` or single-character string is a CJK Unified Ideograph (excludes Kana)."""
    if not value:
        return False
    s = value.strip()
    try:
        if s.upper().startswith("U+"):
            cp = int(s[2:], 16)
        elif len(s) == 1:
            cp = ord(s)
        else:
            return False
    except ValueError:
        return False
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x3FFFF
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_clean_crop(im: Image.Image) -> bool:
    """Reject tiny, washed-out, all-ink, or heavy-speckle bad-scan crops."""
    if min(im.size) < 20:
        return False
    probe = im.convert("L")
    probe.thumbnail((72, 72), Image.Resampling.LANCZOS)
    arr = np.asarray(probe, dtype=np.float32)
    if float(arr.std()) < 22.0:
        return False
    thresh = otsu(arr.astype(np.uint8))
    ink = arr < thresh
    ink_ratio = float(ink.mean())
    if ink_ratio < 0.04 or ink_ratio > 0.58:
        return False
    # Reject heavy grain/bleed-through noise: 1-pixel transitions at 72px
    h_trans = float((ink[:, 1:] != ink[:, :-1]).mean())
    v_trans = float((ink[1:, :] != ink[:-1, :]).mean())
    return (h_trans + v_trans) * 0.5 < 0.18


def load_image_index(atlas_root: Path) -> dict[str, str]:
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


def thumb_uri(im: Image.Image, *, edge: int = 72) -> str:
    copy = im.convert("L")
    copy.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_book_review_html(proposals: list[dict], checkpoint_name: str, checkpoint_sha256: str) -> str:
    esc = html.escape
    today = date.today().isoformat()
    cards = []
    for p in proposals:
        thumbs = "".join(
            f'<img src="{uri}" title="{esc(st)} ({conf:.0%})">'
            for uri, st, conf in p["thumbs"]
        )
        shares = ", ".join(f"{k} {v}" for k, v in sorted(p["counts"].items(), key=lambda kv: -kv[1]))
        badge = "clear" if p["clear"] else "review"
        live_tag = f" · {p['live_crops']:,} live" if p.get("live_crops") else ""
        cards.append(
            f'<article class="doc {badge}" data-doc="{esc(p["document_id"])}" '
            f'data-style="{esc(p["atlas_style"])}" data-crops="{p["crops"]}" '
            f'data-clear="{"1" if p["clear"] else "0"}">'
            f'<header><h2>{esc(p["document_id"])}</h2>'
            f'<span class="pill {badge}">{esc(p["atlas_style"])} · {p["share"]:.0%} · p̄={p["mean_conf"]:.2f}</span>'
            f'<span class="meta">{esc(p["corpus"])}{live_tag} · {p["crops"]} sampled ({esc(shares)})</span></header>'
            f'<div class="thumbs">{thumbs}</div>'
            f'<div class="btns">'
            + "".join(
                f'<button type="button" data-pick="{st}" class="{"on" if st == p["atlas_style"] and p["clear"] else ""}">{st}</button>'
                for st in ("regular", "running", "cursive", "clerical", "seal", "ming", "gothic", "mixed")
            )
            + '<button type="button" data-pick="">skip</button></div></article>'
        )

    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Book Style Proposals — glyph-style</title>
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fafafa,#121215);--sf:light-dark(#fff,#1b1b1f);--ink:light-dark(#19191c,#e6e6ea);--mut:light-dark(#77777f,#9d9da6);--ln:light-dark(#e3e3e7,#2e2e35);--ac:#6356e5;--ok:#2e6b45;--warn:#996c1f}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Inter,"Noto Sans CJK TC",system-ui,sans-serif}}
.wrap{{max-width:1100px;margin:0 auto;padding:18px 16px 60px}}
.bar{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--ln);padding:10px 0;display:flex;gap:10px;align-items:center;z-index:2}}
.bar button{{padding:6px 12px;border:1px solid var(--ln);border-radius:6px;background:var(--sf);color:var(--ink);cursor:pointer}}
.bar button.pri{{background:var(--ac);border-color:var(--ac);color:#fff;font-weight:600}}
.doc{{background:var(--sf);border:1px solid var(--ln);border-radius:10px;padding:12px 14px;margin:12px 0;display:grid;gap:8px}}
.doc header{{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:baseline}}
.doc h2{{margin:0;font:600 14px ui-monospace,monospace}}
.pill{{font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid currentColor}}
.pill.clear{{color:var(--ok)}} .pill.review{{color:var(--warn)}}
.meta{{font-size:12px;color:var(--mut)}}
.thumbs{{display:flex;flex-wrap:wrap;gap:5px}}
.thumbs img{{width:64px;height:64px;object-fit:contain;background:#fff;border:1px solid var(--ln);border-radius:4px}}
.btns{{display:flex;flex-wrap:wrap;gap:5px}}
.btns button{{padding:3px 10px;border:1px solid var(--ln);border-radius:999px;background:var(--bg);color:var(--ink);cursor:pointer;font-size:12px}}
.btns button.on{{background:var(--ac);border-color:var(--ac);color:#fff;font-weight:600}}
textarea{{width:100%;min-height:180px;font:12px ui-monospace,monospace;background:var(--sf);color:var(--ink);border:1px solid var(--ln);border-radius:8px;padding:8px}}
</style>
<div class="wrap">
<h1>Book Style Proposals ({len(proposals)} unassessed books)</h1>
<div class="bar">
  <span id="cnt"></span>
  <button type="button" id="accept-clear">Select all clear</button>
  <button type="button" id="copy-yaml" class="pri">Copy document-styles.yaml entries</button>
</div>
<textarea id="out" hidden readonly></textarea>
{"".join(cards)}
</div>
<script>
const MODEL = {json.dumps(checkpoint_name)};
const SHA = {json.dumps(checkpoint_sha256)};
const TODAY = {json.dumps(today)};
function refresh() {{
  const n = document.querySelectorAll('.doc .btns button.on').length;
  document.querySelector('#cnt').textContent = `${{n}} / ${{document.querySelectorAll('.doc').length}} selected`;
}}
document.addEventListener('click', async e => {{
  const b = e.target.closest('.doc .btns button');
  if (b) {{
    for (const x of b.parentElement.querySelectorAll('button')) x.classList.remove('on');
    if (b.dataset.pick) b.classList.add('on');
    refresh();
    return;
  }}
  if (e.target.id === 'accept-clear') {{
    for (const d of document.querySelectorAll('.doc[data-clear="1"]')) {{
      for (const x of d.querySelectorAll('.btns button')) x.classList.toggle('on', x.dataset.pick === d.dataset.style);
    }}
    refresh();
  }}
  if (e.target.id === 'copy-yaml') {{
    const lines = [];
    for (const d of document.querySelectorAll('.doc')) {{
      const on = d.querySelector('.btns button.on');
      if (!on || !on.dataset.pick) continue;
      lines.push(
        `  ${{JSON.stringify(d.dataset.doc)}}:`,
        `    style: ${{on.dataset.pick}}`,
        `    evidence:`,
        `      - source: reviewer`,
        `        reviewed: ${{TODAY}}`,
        `        note: "confirmed from glyph-style batch contact sheet"`,
        `      - source: style-teacher`,
        `        checkpoint_sha256: ${{SHA}}`,
        `        model: ${{JSON.stringify(MODEL)}}`,
        `        crops: ${{d.dataset.crops}}`,
        `        suggested: ${{d.dataset.style}}`
      );
    }}
    const out = document.querySelector('#out');
    out.value = lines.join('\\n') + (lines.length ? '\\n' : '');
    out.hidden = false;
    try {{ await navigator.clipboard.writeText(out.value); }} catch {{}}
  }}
}});
refresh();
</script></html>"""


def _load_live_unassessed(atlas_root: Path) -> tuple[dict[str, int], set[str]]:
    """Return ({doc_key: live_unassessed_crop_count}, {doc_key_with_own_review_style})."""
    out_dir = atlas_root / "work/atlas-v3/out"
    mirror_p = out_dir / "mirror.sqlite"
    atlas_p = out_dir / "atlas.sqlite"
    if not mirror_p.is_file() or not atlas_p.is_file():
        return {}, set()
    mirror = sqlite3.connect(f"file:{mirror_p}?mode=ro", uri=True)
    atlas = sqlite3.connect(f"file:{atlas_p}?mode=ro", uri=True)
    try:
        id_to_key = {row[1]: row[0] for row in mirror.execute("SELECT key, id FROM books")}
        live: dict[str, int] = {}
        for bid, cnt in atlas.execute("SELECT book, COUNT(*) FROM crops WHERE style = 2 GROUP BY book"):
            if bid in id_to_key:
                live[id_to_key[bid]] = int(cnt)
        # Exclude books that already have a crop with an own review style (refused by scripts/atlas3/styles.py)
        blocked: set[str] = set()
        for (bid,) in atlas.execute(
            "SELECT DISTINCT c.book FROM events e JOIN crops c ON c.id=e.crop "
            "WHERE e.kind=9 AND e.style IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM events l WHERE l.crop=e.crop AND l.kind=9 AND l.revision>e.revision)"
        ):
            if bid in id_to_key:
                blocked.add(id_to_key[bid])
        for (bid,) in atlas.execute(
            "SELECT DISTINCT c.book FROM reviews r JOIN crops c ON c.id=r.crop WHERE r.style IS NOT r.base_style"
        ):
            if bid in id_to_key:
                blocked.add(id_to_key[bid])
        return live, blocked
    finally:
        mirror.close()
        atlas.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Path to glyph-style .pt or .onnx")
    parser.add_argument("--corpora", nargs="*", default=[], help="Corpus folder names under work/")
    parser.add_argument("--all-corpora", action="store_true", help="Scan all corpora under work/")
    parser.add_argument("--live-only", action="store_true", help="Only score books with live unassessed crops in atlas.sqlite")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--per-doc", type=int, default=16, help="Clean crops sampled per document")
    parser.add_argument("--pages-per-doc", type=int, default=3, help="Spread-out pages opened per document")
    parser.add_argument("--max-docs", type=int, default=200, help="Max unassessed documents total (0 = unlimited)")
    parser.add_argument("--clear-share", type=float, default=0.85)
    parser.add_argument("--clear-conf", type=float, default=0.75)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    atlas_root = args.atlas_root.resolve()
    confirmed = yaml.safe_load(
        (atlas_root / "data/vocab/document-styles.yaml").read_text(encoding="utf-8")
    )["documents"]
    live_counts, blocked_docs = _load_live_unassessed(atlas_root)
    image_index = load_image_index(atlas_root)
    clf = StyleClassifier(args.model, device=args.device)
    model_sha = _file_sha256(args.model)
    tax = default_taxonomy()

    corpora = list(args.corpora)
    if args.all_corpora or not corpora:
        corpora = sorted(p.parent.name for p in (atlas_root / "work").glob("*/units.parquet"))

    # Gather candidate crops per document across requested corpora (skipping docs with own unit/page styles)
    by_doc_pages: dict[str, dict[str, list[tuple[str, dict]]]] = defaultdict(lambda: defaultdict(list))
    doc_corpus: dict[str, str] = {}
    own_styled_docs: set[str] = set()

    for corpus_name in corpora:
        units_path = atlas_root / "work" / corpus_name / "units.parquet"
        pages_path = atlas_root / "work" / corpus_name / "pages.parquet"
        if not units_path.is_file() or not pages_path.is_file():
            continue
        p_schema = set(pq.read_schema(pages_path).names)
        p_cols = ["id", "document_id", "image"] + (["style"] if "style" in p_schema else [])
        pages_tbl = pq.read_table(pages_path, columns=p_cols)
        p_styles = pages_tbl["style"].to_pylist() if "style" in p_schema else [None] * pages_tbl.num_rows
        page_info: dict[str, tuple[str, str]] = {}
        for pid, did, url, pst in zip(
            pages_tbl["id"].to_pylist(),
            pages_tbl["document_id"].to_pylist(),
            pages_tbl["image"].to_pylist(),
            p_styles,
            strict=True,
        ):
            doc_key = did or corpus_name
            if pst not in (None, "", "unassessed"):
                own_styled_docs.add(doc_key)
            if pid and url and url in image_index:
                page_info[pid] = (doc_key, url)

        u_schema = set(pq.read_schema(units_path).names)
        u_cols = ["id", "document_id", "page_id", "box", "script"]
        if "style" in u_schema:
            u_cols.append("style")
        if "unicode" in u_schema:
            u_cols.append("unicode")
        units_tbl = pq.read_table(units_path, columns=u_cols)
        u_styles = units_tbl["style"].to_pylist() if "style" in u_schema else [None] * units_tbl.num_rows
        u_codes = units_tbl["unicode"].to_pylist() if "unicode" in u_schema else [None] * units_tbl.num_rows
        for uid, did, pid, box, script, ust, ucode in zip(
            units_tbl["id"].to_pylist(),
            units_tbl["document_id"].to_pylist(),
            units_tbl["page_id"].to_pylist(),
            units_tbl["box"].to_pylist(),
            units_tbl["script"].to_pylist(),
            u_styles,
            u_codes,
            strict=True,
        ):
            if pid in page_info:
                p_doc, url = page_info[pid]
                doc_id = did or p_doc
            else:
                doc_id = did or corpus_name
                url = None
            if ust not in (None, "", "unassessed"):
                own_styled_docs.add(doc_id)
                continue
            if not url or script != "han" or not box:
                continue
            # Exclude Kana and non-Han symbols even if upstream tagged them `script == "han"`
            if ucode is not None and not _is_han_unicode(ucode):
                continue
            if doc_id in confirmed or doc_id in blocked_docs:
                continue
            if args.live_only and doc_id not in live_counts:
                continue
            if doc_id not in doc_corpus:
                doc_corpus[doc_id] = corpus_name
            by_doc_pages[doc_id][url].append((uid, box))

    eligible_docs = [d for d in by_doc_pages if d not in own_styled_docs]
    eligible_docs.sort(key=lambda d: (-live_counts.get(d, 0), _rank(d)))
    if args.max_docs > 0:
        eligible_docs = eligible_docs[: args.max_docs]

    proposals: list[dict] = []
    page_cache: dict[str, Image.Image] = {}
    try:
        for doc_id in eligible_docs:
            pages_map = by_doc_pages[doc_id]
            urls = sorted(pages_map.keys())
            if len(urls) > args.pages_per_doc:
                step = len(urls) / args.pages_per_doc
                chosen_urls = [urls[min(len(urls) - 1, int((i + 0.5) * step))] for i in range(args.pages_per_doc)]
                # keep extra fallback pages in case chosen pages have bad scans
                rest_urls = [u for u in urls if u not in set(chosen_urls)]
                ordered_urls = chosen_urls + rest_urls[:4]
            else:
                ordered_urls = urls

            batch_items: list[tuple[str, str, Image.Image]] = []
            per_page_cap = max(4, (args.per_doc + max(1, len(ordered_urls[: args.pages_per_doc])) - 1) // max(1, len(ordered_urls[: args.pages_per_doc])))
            for url in ordered_urls:
                if len(batch_items) >= args.per_doc:
                    break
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
                cands = sorted(pages_map[url], key=lambda x: _rank(x[0]))
                taken_here = 0
                for uid, box in cands:
                    if len(batch_items) >= args.per_doc or taken_here >= per_page_cap:
                        break
                    cropped = crop_box(page_cache[url], box)
                    if cropped is not None and _is_clean_crop(cropped):
                        batch_items.append((uid, url, cropped))
                        taken_here += 1
            if len(batch_items) < 4:
                continue
            preds = clf.predict_batch(batch_items)
            counts = Counter(p.style for p in preds)
            top_style, top_n = counts.most_common(1)[0]
            share = top_n / len(preds)
            mean_conf = sum(p.probabilities.get(p.style, 0.0) for p in preds) / len(preds)
            atlas_style = tax.to_glyph_atlas(top_style) or top_style
            clear = share >= args.clear_share and mean_conf >= args.clear_conf
            thumbs = [
                (thumb_uri(im), pr.style, pr.probabilities.get(pr.style, 0.0))
                for (_, _, im), pr in zip(batch_items[:12], preds[:12], strict=True)
            ]
            proposals.append(
                {
                    "document_id": doc_id,
                    "corpus": doc_corpus[doc_id],
                    "live_crops": live_counts.get(doc_id, 0),
                    "crops": len(preds),
                    "style": top_style,
                    "atlas_style": atlas_style,
                    "share": round(share, 3),
                    "mean_conf": round(mean_conf, 3),
                    "clear": clear,
                    "counts": dict(counts),
                    "thumbs": thumbs,
                }
            )
    finally:
        for opened in page_cache.values():
            opened.close()

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "proposals.jsonl").open("w", encoding="utf-8") as handle:
        for p in proposals:
            row = {k: v for k, v in p.items() if k != "thumbs"}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "book-review.html").write_text(
        render_book_review_html(proposals, f"glyph-style/{args.model.parent.name}", model_sha),
        encoding="utf-8",
    )
    clear_n = sum(p["clear"] for p in proposals)
    clear_crops = sum(p["live_crops"] for p in proposals if p["clear"])
    total_crops = sum(p["live_crops"] for p in proposals)
    print(
        json.dumps(
            {
                "documents": len(proposals),
                "clear": clear_n,
                "review": len(proposals) - clear_n,
                "clear_live_crops": clear_crops,
                "total_live_crops": total_crops,
                "skipped_own_style_docs": len(own_styled_docs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
