"""GPU batch style predictor & auto-saving book-level contact sheet for `glyph-atlas`.

Samples up to `--per-doc` Han crops per unassessed document directly from `work/<corpus>/*.parquet`
and `cache/images/index.parquet`, runs a calibrated `glyph-style` checkpoint (`.pt` on CUDA or
`.onnx`), aggregates per-document style agreement, and writes:
- `proposals.jsonl`: per-document predicted style, share, mean confidence, and crop counts
- `book-review.html`: keyboard-first auto-saving contact sheet (`--serve` / `--serve-dir`) that
  persists every click directly to `decisions.jsonl` and `decisions.yaml` (ready for
  `data/vocab/document-styles.yaml`, followed by `scripts/atlas3/styles.py` + `publish.py`).
"""
# ruff: noqa: E501
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import sqlite3
import threading
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from PIL import Image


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
    import numpy as np
    from PIL import Image as PilImage

    from glyph_style.preprocess import otsu

    if min(im.size) < 20:
        return False
    probe = im.convert("L")
    probe.thumbnail((72, 72), PilImage.Resampling.LANCZOS)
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
    import pyarrow.parquet as pq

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
    from PIL import Image as PilImage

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
        crop.thumbnail((max_edge, max_edge), PilImage.Resampling.LANCZOS)
    return crop


def thumb_uri(im: Image.Image, *, edge: int = 72) -> str:
    from PIL import Image as PilImage

    copy = im.convert("L")
    copy.thumbnail((edge, edge), PilImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


STYLE_CHOICES: tuple[tuple[str, str, str], ...] = (
    ("1", "regular", "楷書"),
    ("2", "running", "行書"),
    ("3", "cursive", "草書"),
    ("4", "clerical", "隸書"),
    ("5", "seal", "篆書"),
    ("6", "ming", "宋明"),
    ("7", "gothic", "黑體"),
    ("8", "mixed", "混合"),
)
VALID_STYLES = frozenset(key for _, key, _ in STYLE_CHOICES)
STYLE_ZH: dict[str, str] = {key: zh for _, key, zh in STYLE_CHOICES}
STYLE_ZH["fangsong"] = "仿宋"
SKIP_STYLE = "skip"


def format_decisions_yaml(decisions: dict[str, dict]) -> str:
    """Render confirmed decisions as `document-styles.yaml` entries."""
    lines: list[str] = []
    for doc_id, rec in decisions.items():
        style = rec.get("style") or ""
        if not style or style == SKIP_STYLE:
            continue
        reviewed = rec.get("reviewed") or date.today().isoformat()
        model = rec.get("model") or "glyph-style"
        sha = rec.get("sha") or ""
        crops = int(rec.get("crops") or 0)
        suggested = rec.get("suggested") or style
        lines.extend(
            [
                f"  {json.dumps(doc_id, ensure_ascii=False)}:",
                f"    style: {style}",
                "    evidence:",
                "      - source: reviewer",
                f"        reviewed: {reviewed}",
                '        note: "confirmed from glyph-style batch contact sheet"',
                "      - source: style-teacher",
                f"        checkpoint_sha256: {sha}",
                f"        model: {json.dumps(model, ensure_ascii=False)}",
                f"        crops: {crops}",
                f"        suggested: {suggested}",
            ]
        )
    return "\n".join(lines) + ("\n" if lines else "")


class DecisionStore:
    """Thread-safe append-only JSONL + atomic YAML store for book-review decisions."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.jsonl_path = out_dir / "decisions.jsonl"
        self.yaml_path = out_dir / "decisions.yaml"
        self._lock = threading.Lock()
        self._state: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.jsonl_path.is_file():
            return
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc = rec.get("doc")
                if not doc:
                    continue
                if rec.get("style"):
                    self._state[doc] = rec
                else:
                    self._state.pop(doc, None)

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {doc: rec["style"] for doc, rec in self._state.items() if rec.get("style")}

    def record(self, items: list[dict]) -> dict:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        today = date.today().isoformat()
        with self._lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                for raw in items:
                    doc = str(raw.get("doc") or "").strip()
                    if not doc:
                        continue
                    style = str(raw.get("style") or "").strip()
                    if style and style not in VALID_STYLES and style != SKIP_STYLE:
                        continue
                    rec = {
                        "ts": now,
                        "reviewed": str(raw.get("reviewed") or today),
                        "doc": doc,
                        "style": style,
                        "crops": int(raw.get("crops") or 0),
                        "suggested": str(raw.get("suggested") or style),
                        "model": str(raw.get("model") or "glyph-style"),
                        "sha": str(raw.get("sha") or ""),
                    }
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if style:
                        self._state[doc] = rec
                    else:
                        self._state.pop(doc, None)
            tmp_yaml = self.yaml_path.with_suffix(".yaml.tmp")
            tmp_yaml.write_text(format_decisions_yaml(self._state), encoding="utf-8")
            os.replace(tmp_yaml, self.yaml_path)
            styled_count = sum(1 for rec in self._state.values() if rec.get("style") and rec.get("style") != SKIP_STYLE)
            skipped_count = sum(1 for rec in self._state.values() if rec.get("style") == SKIP_STYLE)
            return {"ok": True, "count": styled_count, "skipped": skipped_count, "yaml_path": str(self.yaml_path.name)}


def serve_book_review(out_dir: Path, *, host: str = "0.0.0.0", port: int = 8791) -> None:
    """Serve `book-review.html` with live `/api/decisions` and `/api/decision` auto-save."""
    out_dir = out_dir.resolve()
    html_path = out_dir / "book-review.html"
    if not html_path.is_file():
        raise FileNotFoundError(f"Missing {html_path}")
    store = DecisionStore(out_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html", "/book-review.html"):
                body = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/decisions":
                decisions = store.snapshot()
                self._send_json({"decisions": decisions, "count": len(decisions)})
                return
            if path == "/api/decisions.yaml":
                body = store.yaml_path.read_bytes() if store.yaml_path.is_file() else b""
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/yaml; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/decision":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"ok": False, "error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                return
            items = payload.get("items") if isinstance(payload, dict) and "items" in payload else [payload]
            if not isinstance(items, list):
                self._send_json({"ok": False, "error": "expected object or items list"}, HTTPStatus.BAD_REQUEST)
                return
            result = store.record([item for item in items if isinstance(item, dict)])
            self._send_json(result)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving {html_path.name} on http://127.0.0.1:{port}/ (auto-saving to {out_dir.name}/decisions.yaml)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def render_book_review_html(proposals: list[dict], checkpoint_name: str, checkpoint_sha256: str) -> str:
    esc = html.escape
    today = date.today().isoformat()
    cards = []
    for idx, p in enumerate(proposals):
        thumbs = "".join(
            f'<img src="{uri}" title="{esc(st)} ({conf:.0%})" loading="lazy">'
            for uri, st, conf in p["thumbs"]
        )
        shares = " · ".join(
            f"{STYLE_ZH.get(k, k)} {v}"
            for k, v in sorted(p["counts"].items(), key=lambda kv: -kv[1])
        )
        badge = "clear" if p["clear"] else "review"
        badge_zh = "高信心" if p["clear"] else "待審"
        style_zh = STYLE_ZH.get(p["atlas_style"], p["atlas_style"])
        live_tag = f" · {p['live_crops']:,} live" if p.get("live_crops") else ""
        buttons = "".join(
            f'<button type="button" data-pick="{st}" class="{"suggested" if st == p["atlas_style"] else ""}" title="{zh} ({st}, {key})">'
            f'<kbd>{key}</kbd>{zh}<span class="en">{st}</span></button>'
            for key, st, zh in STYLE_CHOICES
        )
        cards.append(
            f'<article class="doc {badge}" data-idx="{idx}" data-doc="{esc(p["document_id"])}" '
            f'data-style="{esc(p["atlas_style"])}" data-crops="{p["crops"]}" '
            f'data-clear="{"1" if p["clear"] else "0"}">'
            f'<header>'
            f'<div class="title-row"><h2>{esc(p["document_id"])}</h2>'
            f'<span class="pill {badge}">{badge_zh} · {esc(style_zh)} {p["share"]:.0%} · p̄={p["mean_conf"]:.2f}</span>'
            f'<span class="saved-tag" aria-live="polite"></span></div>'
            f'<div class="meta">{esc(p["corpus"])}{live_tag} · {p["crops"]} sampled ({esc(shares)})</div>'
            f'</header>'
            f'<div class="thumbs">{thumbs}</div>'
            f'<div class="btns">{buttons}'
            f'<button type="button" class="skip-btn" data-pick="skip" title="略過 (0 / s)"><kbd>0</kbd>略過</button>'
            f'</div></article>'
        )

    clear_count = sum(1 for p in proposals if p["clear"])
    review_count = len(proposals) - clear_count

    return f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>書體批次審閱 — glyph-style</title>
<style>
:root{{
  color-scheme:light dark;
  --bg:#fafafa;--sf:#ffffff;--sf2:#f3f3f6;--ink:#19191c;--mut:#77777f;--ln:#e3e3e7;
  --ac:#6356e5;--ac-bg:rgba(99,86,229,.1);--ok:#2e6b45;--ok-bg:rgba(46,107,69,.1);
  --warn:#996c1f;--warn-bg:rgba(153,108,31,.1);--thumb-bg:#ffffff;
}}
:root[data-theme="dark"]{{
  --bg:#121215;--sf:#1b1b1f;--sf2:#24242a;--ink:#e6e6ea;--mut:#9d9da6;--ln:#2e2e35;
  --ac:#8b82f6;--ac-bg:rgba(139,130,246,.16);--ok:#62c588;--ok-bg:rgba(98,197,136,.14);
  --warn:#e0a84b;--warn-bg:rgba(224,168,75,.14);--thumb-bg:#f4f4f6;
}}
*{{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:var(--ln) transparent}}
::-webkit-scrollbar{{width:6px;height:6px}}
::-webkit-scrollbar-track{{background:transparent}}
::-webkit-scrollbar-thumb{{background:var(--ln);border-radius:3px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Inter,"Noto Sans TC","Noto Sans CJK TC",system-ui,sans-serif}}
.wrap{{max-width:1120px;margin:0 auto;padding:18px 18px 80px}}
.top{{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:10px}}
.top h1{{margin:0;font-size:20px;font-weight:700;letter-spacing:-.01em}}
.top .sub{{font-size:12px;color:var(--mut)}}
.bar{{position:sticky;top:0;z-index:10;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--ln);padding:10px 0 8px;margin-bottom:14px}}
.bar-row{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.status-pill{{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;background:var(--ok-bg);color:var(--ok)}}
.status-pill.saving{{background:var(--ac-bg);color:var(--ac)}}
.status-pill.offline{{background:var(--warn-bg);color:var(--warn)}}
.status-dot{{width:7px;height:7px;border-radius:50%;background:currentColor}}
.tabs{{display:inline-flex;gap:4px;background:var(--sf2);padding:3px;border-radius:8px;border:1px solid var(--ln)}}
.tabs button{{border:0;background:transparent;color:var(--mut);padding:4px 10px;border-radius:6px;font-size:12px;font-weight:500;cursor:pointer}}
.tabs button.active{{background:var(--sf);color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.06)}}
.spacer{{flex:1}}
.act-btn{{padding:5px 11px;border:1px solid var(--ln);border-radius:7px;background:var(--sf);color:var(--ink);cursor:pointer;font-size:12px;font-weight:500}}
.act-btn:hover{{border-color:var(--ac);color:var(--ac)}}
.act-btn.pri{{background:var(--ac);border-color:var(--ac);color:#fff}}
.act-btn.pri:hover{{opacity:.92;color:#fff}}
.prog-track{{height:3px;background:var(--ln);border-radius:999px;margin-top:8px;overflow:hidden}}
.prog-fill{{height:100%;width:0%;background:var(--ac);transition:width .18s ease}}
.keys-hint{{font-size:11px;color:var(--mut);margin-top:5px;display:flex;gap:12px;flex-wrap:wrap}}
.doc{{background:var(--sf);border:1px solid var(--ln);border-radius:12px;padding:14px 16px;margin:12px 0;display:grid;gap:10px;transition:border-color .15s,box-shadow .15s}}
.doc.focused{{border-color:var(--ac);box-shadow:0 0 0 2px var(--ac-bg)}}
.doc.decided{{border-left:3px solid var(--ok)}}
.doc.skipped{{border-left:3px solid var(--mut);opacity:.72}}
.doc[hidden]{{display:none}}
.title-row{{display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center}}
.doc h2{{margin:0;font:600 14px ui-monospace,SFMono-Regular,Menlo,monospace}}
.pill{{font-size:12px;padding:2px 8px;border-radius:999px;font-weight:500}}
.pill.clear{{background:var(--ok-bg);color:var(--ok)}}
.pill.review{{background:var(--warn-bg);color:var(--warn)}}
.saved-tag{{font-size:11px;font-weight:600;color:var(--ok);margin-left:auto}}
.meta{{font-size:12px;color:var(--mut);margin-top:2px}}
.thumbs{{display:flex;flex-wrap:wrap;gap:6px}}
.thumbs img{{width:72px;height:72px;object-fit:contain;background:var(--thumb-bg);border:1px solid var(--ln);border-radius:6px;padding:2px}}
.btns{{display:flex;flex-wrap:wrap;gap:6px}}
.btns button{{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border:1px solid var(--ln);border-radius:8px;background:var(--bg);color:var(--ink);cursor:pointer;font-size:13px;font-weight:500;transition:all .12s}}
.btns button.suggested:not(.on){{background:var(--ac-bg);border-color:color-mix(in srgb,var(--ac) 55%,transparent);color:var(--ac);font-weight:600}}
.btns button.suggested:not(.on) kbd,.btns button.suggested:not(.on) .en{{color:var(--ac);border-color:color-mix(in srgb,var(--ac) 45%,transparent)}}
.btns button:hover{{border-color:var(--ac)}}
.btns button.on{{background:var(--ac);border-color:var(--ac);color:#fff;font-weight:600}}
.btns button.on kbd,.btns button.on .en{{color:rgba(255,255,255,.85);border-color:rgba(255,255,255,.35)}}
.btns button.skip-btn{{color:var(--mut)}}
.btns button.skip-btn.on{{background:var(--sf2);border-color:var(--mut);color:var(--ink)}}
.btns button.skip-btn.on kbd{{color:var(--ink);border-color:var(--mut)}}
.btns kbd{{font:600 10px ui-monospace,monospace;padding:1px 4px;border:1px solid var(--ln);border-radius:4px;color:var(--mut)}}
.btns .en{{font-size:11px;color:var(--mut);font-weight:400}}
.empty-msg{{text-align:center;color:var(--mut);padding:48px 16px;font-size:14px}}
</style>
<div class="wrap">
  <div class="top">
    <h1>書體批次審閱</h1>
    <span class="sub">{len(proposals)} 本未標註 · {review_count} 待審 · {clear_count} 高信心 · {esc(checkpoint_name)}</span>
  </div>
  <div class="bar">
    <div class="bar-row">
      <span id="save-pill" class="status-pill"><span class="status-dot"></span><span id="save-txt">載入中…</span></span>
      <div class="tabs" role="tablist">
        <button type="button" data-filter="review" class="active">待審 ({review_count})</button>
        <button type="button" data-filter="all">全部 ({len(proposals)})</button>
        <button type="button" data-filter="clear">高信心 ({clear_count})</button>
        <button type="button" data-filter="done">已審 (<span id="done-cnt">0</span>)</button>
        <button type="button" data-filter="skipped">已略過 (<span id="skip-cnt">0</span>)</button>
      </div>
      <div class="spacer"></div>
      <button type="button" id="accept-clear" class="act-btn pri">一鍵採納高信心 ({clear_count})</button>
      <button type="button" id="undo-btn" class="act-btn" disabled>復原 (u)</button>
      <button type="button" id="theme-btn" class="act-btn" title="切換深淺色">☀ / 🌙</button>
    </div>
    <div class="prog-track"><div id="prog-fill" class="prog-fill"></div></div>
    <div class="keys-hint">
      <span>j / k 切換書目</span>
      <span>Enter 採納預選</span>
      <span>1楷 2行 3草 4隸 5篆 6宋明 7黑 8混</span>
      <span>0 略過 · u 復原</span>
    </div>
  </div>
  <div id="cards">{"".join(cards)}</div>
  <div id="empty" class="empty-msg" hidden>此篩選分類目前沒有待處理的書目。</div>
</div>
<script>
const MODEL = {json.dumps(checkpoint_name)};
const SHA = {json.dumps(checkpoint_sha256)};
const TODAY = {json.dumps(today)};
const KEY_MAP = {{'1':'regular','2':'running','3':'cursive','4':'clerical','5':'seal','6':'ming','7':'gothic','8':'mixed','0':'skip','s':'skip'}};
const STYLE_ZH = {json.dumps(STYLE_ZH, ensure_ascii=False)};
const docs = Array.from(document.querySelectorAll('.doc'));
const state = new Map();
const historyStack = [];
let activeFilter = {json.dumps("review" if review_count > 0 else "all")};
let focusedDoc = null;
let serverOnline = false;

function applyTheme(t) {{
  document.documentElement.dataset.theme = t;
  localStorage.setItem('glyph-style-theme', t);
}}
const savedTheme = localStorage.getItem('glyph-style-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
applyTheme(savedTheme);
document.querySelector('#theme-btn').addEventListener('click', () => {{
  applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
}});

function setSavePill(mode, text) {{
  const pill = document.querySelector('#save-pill');
  pill.className = 'status-pill' + (mode ? ' ' + mode : '');
  document.querySelector('#save-txt').textContent = text;
}}

function renderDoc(el) {{
  const pick = state.get(el.dataset.doc) || '';
  const isSkip = pick === 'skip';
  el.classList.toggle('decided', Boolean(pick) && !isSkip);
  el.classList.toggle('skipped', isSkip);
  for (const b of el.querySelectorAll('.btns button')) {{
    b.classList.toggle('on', Boolean(pick) && b.dataset.pick === pick);
  }}
  el.querySelector('.saved-tag').textContent = isSkip ? '— 已略過' : (pick ? `✓ ${{STYLE_ZH[pick] || pick}}` : '');
}}

function visibleDocs() {{
  return docs.filter(el => !el.hidden);
}}

function setFocus(el, scroll = false) {{
  if (focusedDoc) focusedDoc.classList.remove('focused');
  focusedDoc = el;
  if (focusedDoc) {{
    focusedDoc.classList.add('focused');
    if (scroll) focusedDoc.scrollIntoView({{block: 'center', behavior: 'smooth'}});
  }}
}}

function applyFilter() {{
  let shown = 0;
  for (const el of docs) {{
    const pick = state.get(el.dataset.doc) || '';
    const isSkip = pick === 'skip';
    const decided = Boolean(pick) && !isSkip;
    const handled = Boolean(pick);
    const isClear = el.dataset.clear === '1';
    let show = true;
    if (activeFilter === 'review') show = !isClear && !handled;
    else if (activeFilter === 'clear') show = isClear;
    else if (activeFilter === 'done') show = decided;
    else if (activeFilter === 'skipped') show = isSkip;
    el.hidden = !show;
    if (show) shown++;
  }}
  document.querySelector('#empty').hidden = shown > 0;
  for (const t of document.querySelectorAll('.tabs button')) {{
    t.classList.toggle('active', t.dataset.filter === activeFilter);
  }}
  const vis = visibleDocs();
  if (!focusedDoc || focusedDoc.hidden) setFocus(vis[0] || null, false);
}}

function refreshCounts() {{
  let styled = 0, skipped = 0;
  for (const v of state.values()) {{
    if (v === 'skip') skipped++;
    else if (v) styled++;
  }}
  document.querySelector('#done-cnt').textContent = String(styled);
  document.querySelector('#skip-cnt').textContent = String(skipped);
  document.querySelector('#prog-fill').style.width = `${{docs.length ? ((styled + skipped) / docs.length) * 100 : 0}}%`;
  document.querySelector('#undo-btn').disabled = historyStack.length === 0;
  if (serverOnline) setSavePill('', `已自動儲存 ${{styled}} 筆` + (skipped ? ` · 略過 ${{skipped}}` : '') + ` / ${{docs.length}}`);
}}

async function persistItems(items) {{
  if (!serverOnline) return;
  setSavePill('saving', '儲存中…');
  try {{
    const res = await fetch('/api/decision', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{items}}),
    }});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    refreshCounts();
  }} catch {{
    serverOnline = false;
    setSavePill('offline', '離線模式（請以 --serve-dir 啟動）');
  }}
}}

async function pickStyle(el, style, {{advance = false, recordUndo = true}} = {{}}) {{
  const docId = el.dataset.doc;
  const prev = state.get(docId) || '';
  if (recordUndo) historyStack.push({{el, prev}});
  if (style) state.set(docId, style);
  else state.delete(docId);
  renderDoc(el);
  refreshCounts();
  await persistItems([{{
    doc: docId,
    style,
    crops: Number(el.dataset.crops || 0),
    suggested: el.dataset.style,
    model: MODEL,
    sha: SHA,
    reviewed: TODAY,
  }}]);
  if (advance) {{
    const vis = visibleDocs();
    const curIdx = vis.indexOf(el);
    applyFilter();
    const nextVis = visibleDocs();
    const stillIdx = nextVis.indexOf(el);
    const nextIdx = stillIdx >= 0
      ? Math.min(stillIdx + 1, nextVis.length - 1)
      : Math.min(Math.max(curIdx, 0), nextVis.length - 1);
    setFocus(nextVis[nextIdx] || null, true);
  }}
}}

document.addEventListener('click', async e => {{
  const tab = e.target.closest('.tabs button');
  if (tab) {{
    activeFilter = tab.dataset.filter;
    applyFilter();
    return;
  }}
  const btn = e.target.closest('.doc .btns button');
  if (btn) {{
    const card = btn.closest('.doc');
    setFocus(card, false);
    await pickStyle(card, btn.dataset.pick, {{advance: activeFilter === 'review' || activeFilter === 'all' || activeFilter === 'clear'}});
    return;
  }}
  if (e.target.id === 'accept-clear') {{
    const items = [];
    for (const el of docs) {{
      if (el.dataset.clear !== '1' || state.has(el.dataset.doc)) continue;
      const st = el.dataset.style;
      state.set(el.dataset.doc, st);
      renderDoc(el);
      items.push({{doc: el.dataset.doc, style: st, crops: Number(el.dataset.crops || 0), suggested: st, model: MODEL, sha: SHA, reviewed: TODAY}});
    }}
    refreshCounts();
    applyFilter();
    if (items.length) await persistItems(items);
    return;
  }}
  if (e.target.id === 'undo-btn' && historyStack.length) {{
    const last = historyStack.pop();
    await pickStyle(last.el, last.prev, {{advance: false, recordUndo: false}});
    applyFilter();
    setFocus(last.el, true);
  }}
}});

document.addEventListener('keydown', async e => {{
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches('input,textarea,select')) return;
  const k = e.key.toLowerCase();
  if (k === 'j' || e.key === 'ArrowDown') {{
    e.preventDefault();
    const vis = visibleDocs();
    const idx = focusedDoc ? vis.indexOf(focusedDoc) : -1;
    setFocus(vis[Math.min(vis.length - 1, idx + 1)] || null, true);
  }} else if (k === 'k' || e.key === 'ArrowUp') {{
    e.preventDefault();
    const vis = visibleDocs();
    const idx = focusedDoc ? vis.indexOf(focusedDoc) : 1;
    setFocus(vis[Math.max(0, idx - 1)] || null, true);
  }} else if (k === 'u' && historyStack.length) {{
    e.preventDefault();
    const last = historyStack.pop();
    await pickStyle(last.el, last.prev, {{advance: false, recordUndo: false}});
    applyFilter();
    setFocus(last.el, true);
  }} else if ((e.key === 'Enter' || e.key === ' ') && focusedDoc) {{
    e.preventDefault();
    await pickStyle(focusedDoc, focusedDoc.dataset.style, {{advance: true}});
  }} else if (Object.prototype.hasOwnProperty.call(KEY_MAP, k) && focusedDoc) {{
    e.preventDefault();
    await pickStyle(focusedDoc, KEY_MAP[k], {{advance: true}});
  }}
}});

async function init() {{
  try {{
    const res = await fetch('/api/decisions');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    serverOnline = true;
    for (const [docId, style] of Object.entries(data.decisions || {{}})) {{
      if (style) state.set(docId, style);
    }}
    for (const el of docs) renderDoc(el);
    refreshCounts();
  }} catch {{
    serverOnline = false;
    setSavePill('offline', '離線檢視（請以 --serve-dir 啟動以自動儲存）');
  }}
  applyFilter();
}}
init();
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
    parser.add_argument("--serve-dir", type=Path, help="Serve an existing output directory with live auto-save")
    parser.add_argument("--serve", action="store_true", help="Start the auto-save review server after generating")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--atlas-root", type=Path)
    parser.add_argument("--model", type=Path, help="Path to glyph-style .pt or .onnx")
    parser.add_argument("--corpora", nargs="*", default=[], help="Corpus folder names under work/")
    parser.add_argument("--all-corpora", action="store_true", help="Scan all corpora under work/")
    parser.add_argument("--live-only", action="store_true", help="Only score books with live unassessed crops in atlas.sqlite")
    parser.add_argument("--out", type=Path, help="Output directory")
    parser.add_argument("--per-doc", type=int, default=16, help="Clean crops sampled per document")
    parser.add_argument("--pages-per-doc", type=int, default=3, help="Spread-out pages opened per document")
    parser.add_argument("--max-docs", type=int, default=200, help="Max unassessed documents total (0 = unlimited)")
    parser.add_argument("--clear-share", type=float, default=0.85)
    parser.add_argument("--clear-conf", type=float, default=0.75)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.serve_dir is not None:
        serve_book_review(args.serve_dir, host=args.host, port=args.port)
        return
    if args.atlas_root is None or args.model is None or args.out is None:
        parser.error("--atlas-root, --model, and --out are required unless --serve-dir is used")

    import pyarrow.parquet as pq
    import yaml
    from PIL import Image as PilImage

    from glyph_style.model import StyleClassifier
    from glyph_style.taxonomy import default_taxonomy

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
            # Require a verified CJK Unified Ideograph codepoint whenever the corpus carries unicode labels (excludes Kana & unlabelled non-Han)
            if "unicode" in u_schema and not _is_han_unicode(ucode):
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
                        page_cache[url] = PilImage.open(page_path)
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
    if args.serve:
        serve_book_review(args.out, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
