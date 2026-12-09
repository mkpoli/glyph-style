"""Generate a self-contained HTML page for human style annotation and review.

Supports both coarse styles and fine subtypes (e.g. `ming/old`, `ming/modern`, `ming/fangsong`,
`regular/woodblock`). Selections persist in browser localStorage and export directly to
`manifest.jsonl`.
"""
# ruff: noqa: E501
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
from pathlib import Path

from PIL import Image

from .schema import Sample
from .taxonomy import StyleTaxonomy, default_taxonomy

THUMB_PX = 96

CSS = """
:root{--bg:#f4f5f2;--surface:#fff;--ink:#1b1f24;--muted:#5a626c;--line:#d5d9d3;--accent:#284d85;--on-accent:#fff;--paper:#fff;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#131619;--surface:#1c2025;--ink:#e7e9ec;--muted:#9aa1aa;--line:#2f353c;--accent:#9fb8e6;--on-accent:#131619;--paper:#fff;color-scheme:dark}}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI","Noto Sans CJK TC","Noto Sans JP",sans-serif}
.wrap{max-width:1160px;margin:0 auto;padding:12px 16px 48px}
h1{font-size:1.35rem;margin:6px 0 4px}
.lede,.keys{color:var(--muted);margin:0 0 8px}
kbd{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;background:var(--surface)}
.bar{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;padding:10px 0}
.bar .count{font-variant-numeric:tabular-nums;margin-right:auto}
button{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:4px 11px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--accent);color:var(--accent);font-weight:600}
button.primary{background:var(--accent);border-color:var(--accent);color:var(--on-accent);font-weight:600}
textarea{width:100%;min-height:160px;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:8px;box-sizing:border-box;margin:8px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:10px;margin-top:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px;display:grid;gap:8px}
.card.current{box-shadow:inset 0 0 0 2px var(--accent)}
.head{display:flex;gap:10px;align-items:center}
.head img{width:84px;height:84px;object-fit:contain;background:var(--paper);border:1px solid var(--line);border-radius:4px;flex:none}
.meta{min-width:0;display:grid;gap:2px}
.meta .char{font-size:1.25rem;font-weight:600;line-height:1.2}
.meta code{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);word-break:break-all}
.choices{display:flex;flex-wrap:wrap;gap:4px}
.choices label{display:inline-flex;align-items:center;gap:4px;border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:12px;cursor:pointer;user-select:none}
.choices label.initial{border-style:dashed;border-color:var(--accent)}
.choices input{position:absolute;opacity:0;pointer-events:none}
.choices label:has(input:checked){background:var(--accent);border-color:var(--accent);border-style:solid;color:var(--on-accent);font-weight:600}
.choices .n{font:10px ui-monospace,SFMono-Regular,Menlo,monospace;opacity:.75}
.sub{display:flex;gap:6px;align-items:center}
.sub select,.sub input{font:12px inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:5px;padding:3px 6px}
.sub input{flex:1;min-width:0}
"""

SCRIPT = r"""
const root = document.querySelector('#app');
const KEY = 'glyph-style-annotate:' + root.dataset.page;
const SUBTYPES = JSON.parse(root.dataset.subtypes);
const cards = () => [...root.querySelectorAll('.card')];
const shown = () => cards().filter(c => !c.hidden);
const coarseOf = c => c.querySelector('input[type=radio]:checked')?.value || '';
const labelOf = c => c.querySelector('.subtype').value || coarseOf(c);
let current = null;

function syncSubtype(card) {
  const coarse = coarseOf(card);
  const sel = card.querySelector('.subtype');
  const opts = SUBTYPES[coarse] || [];
  const prev = sel.value;
  sel.innerHTML = '<option value="">(coarse only)</option>' + opts.map(o => `<option value="${o.id}">${o.id} — ${o.label}</option>`).join('');
  sel.hidden = opts.length === 0;
  if (opts.some(o => o.id === prev)) sel.value = prev;
}

function focusCard(c, scroll = true) {
  if (current) current.classList.remove('current');
  current = c || null;
  if (!current) return;
  current.classList.add('current');
  if (scroll) current.scrollIntoView({block: 'nearest', behavior: 'smooth'});
}

function choose(card, styleId) {
  const coarse = styleId.includes('/') ? styleId.split('/')[0] : styleId;
  const radio = card.querySelector(`input[type=radio][value="${coarse}"]`);
  if (radio) radio.checked = true;
  syncSubtype(card);
  if (styleId.includes('/')) card.querySelector('.subtype').value = styleId;
  save();
}

function nextCard(from) {
  const list = shown(), idx = list.indexOf(from);
  return list.slice(idx + 1).find(c => !coarseOf(c)) || list[idx + 1] || null;
}

function applyFilter() {
  const filter = root.querySelector('.filters [aria-pressed=true]').dataset.filter;
  for (const c of cards()) c.hidden = filter === 'undecided' ? !!coarseOf(c) : false;
}

function refresh() {
  const done = cards().filter(c => !!coarseOf(c)).length;
  root.querySelector('.count').textContent = `${done} of ${cards().length} annotated`;
}

function save() {
  const state = {};
  for (const c of cards()) state[c.dataset.id] = [labelOf(c), c.querySelector('.note').value];
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {}
  refresh();
}

function restore() {
  let state = {};
  try { state = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch {}
  for (const c of cards()) {
    const saved = state[c.dataset.id];
    if (!saved) continue;
    if (saved[0]) choose(c, saved[0]);
    c.querySelector('.note').value = saved[1] || '';
  }
  refresh();
}

function exportJsonl() {
  const lines = [];
  for (const c of cards()) {
    const style = labelOf(c);
    if (!style) continue;
    const rec = JSON.parse(c.dataset.record);
    rec.style = style;
    rec.label_source = 'human-crop';
    const note = c.querySelector('.note').value.trim();
    if (note) rec.notes = note;
    lines.push(JSON.stringify(rec));
  }
  return lines.length ? lines.join('\n') + '\n' : '';
}

root.addEventListener('change', e => {
  const c = e.target.closest('.card');
  if (!c) return;
  if (e.target.type === 'radio') syncSubtype(c);
  save();
  if (e.target.type === 'radio') {
    focusCard(c, false);
    if (root.querySelector('.filters [aria-pressed=true]').dataset.filter === 'undecided') applyFilter();
  }
});
root.addEventListener('input', e => { if (e.target.matches('.note')) save(); });
root.addEventListener('click', async e => {
  const c = e.target.closest('.card');
  if (c && !e.target.closest('label,input,select')) focusCard(c, false);
  const f = e.target.closest('.filters button');
  if (f) {
    for (const b of root.querySelectorAll('.filters button')) b.setAttribute('aria-pressed', String(b === f));
    applyFilter();
    return;
  }
  if (e.target.closest('#copy')) {
    const text = exportJsonl(), out = root.querySelector('#out'), status = root.querySelector('#status');
    if (!text) { status.textContent = 'Annotate at least one crop first.'; out.hidden = true; return; }
    out.value = text; out.hidden = false;
    try { await navigator.clipboard.writeText(text); status.textContent = 'Copied JSONL to clipboard.'; }
    catch { out.focus(); out.select(); status.textContent = 'Selected JSONL below.'; }
  }
});

document.addEventListener('keydown', e => {
  if (e.target instanceof Element && e.target.matches('input[type=text],textarea,select')) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const list = shown();
  if (!list.length) return;
  if (!current || current.hidden) focusCard(list.find(c => !coarseOf(c)) || list[0]);
  const vals = [...current.querySelectorAll('input[type=radio]')].map(i => i.value);
  if (/^[1-9]$/.test(e.key) && vals[Number(e.key) - 1]) {
    choose(current, vals[Number(e.key) - 1]);
    focusCard(nextCard(current));
  } else if (e.key === 'j' || e.key === 'ArrowDown') {
    focusCard(list[Math.min(list.indexOf(current) + 1, list.length - 1)]);
  } else if (e.key === 'k' || e.key === 'ArrowUp') {
    focusCard(list[Math.max(list.indexOf(current) - 1, 0)]);
  } else return;
  e.preventDefault();
});

restore();
applyFilter();
"""


def _thumbnail_data_uri(image_path: Path, *, max_edge: int = THUMB_PX) -> str:
    with Image.open(image_path) as img:
        grey = img.convert("L")
        grey.thumbnail((max_edge, max_edge))
        buf = io.BytesIO()
        grey.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_annotation_page(
    samples: list[Sample],
    base_dir: Path,
    *,
    taxonomy: StyleTaxonomy | None = None,
    title: str = "glyph-style Annotation",
    embed_images: bool = True,
) -> str:
    """Render a self-contained HTML annotation page for `samples`."""
    tax = taxonomy or default_taxonomy()
    coarse_entries = list(tax.coarse)
    subtypes_map = {
        entry.id: [
            {"id": sub.id, "label": f"{sub.en} ({sub.zh})" if sub.zh else sub.en}
            for sub in tax.subtypes_of(entry.id)
        ]
        for entry in coarse_entries
    }
    digest = hashlib.sha256(
        json.dumps([s.id for s in samples]).encode("utf-8")
    ).hexdigest()[:16]
    esc = html.escape
    cards_html: list[str] = []

    for sample in samples:
        img_path = (base_dir / sample.image).resolve()
        src = _thumbnail_data_uri(img_path) if embed_images and img_path.is_file() else sample.image
        slug = hashlib.sha1(sample.id.encode("utf-8")).hexdigest()[:10]
        initial_coarse = tax.to_coarse(sample.style) if tax.is_valid(sample.style) else ""
        radios = "".join(
            f'<label{" class=initial" if entry.id == initial_coarse else ""}>'
            f'<input type=radio name="s-{slug}" value="{esc(entry.id)}">'
            f"{esc(entry.id)}<span class=n>{idx}</span></label>"
            for idx, entry in enumerate(coarse_entries, start=1)
        )
        record_json = esc(json.dumps(sample.to_dict(), ensure_ascii=False))
        char_text = esc(sample.character or "?")
        meta_bits = [sample.id]
        if sample.group_id and sample.group_id != sample.id:
            meta_bits.append(sample.group_id)
        if sample.style:
            meta_bits.append(f"init:{sample.style}")
        cards_html.append(
            f'<article class=card data-id="{esc(sample.id)}" data-record="{record_json}">'
            f'<div class=head><img src="{esc(src)}" alt="{char_text}">'
            f'<div class=meta><span class=char>{char_text}</span>'
            f'<code>{esc(" · ".join(meta_bits))}</code></div></div>'
            f'<div class=choices>{radios}</div>'
            f'<div class=sub><select class=subtype hidden aria-label="Subtype"></select>'
            f'<input class=note type=text placeholder="note" aria-label="Note"></div>'
            f"</article>"
        )

    subtypes_attr = esc(json.dumps(subtypes_map, ensure_ascii=False))
    return (
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title)}</title><style>{CSS}</style>"
        f'<div class=wrap id=app data-page="{digest}" data-subtypes="{subtypes_attr}">'
        f"<h1>{esc(title)}</h1>"
        "<p class=lede>Assign coarse and optional fine styles. Dashed pill shows the initial label. "
        "Progress saves in browser localStorage; export writes JSONL with <code>label_source: human-crop</code>.</p>"
        "<p class=keys><kbd>1</kbd>–<kbd>7</kbd> choose coarse style and advance, "
        "<kbd>j</kbd>/<kbd>k</kbd> move between crops.</p>"
        '<div class=bar><span class=count></span>'
        '<span class=filters role=group aria-label=Filter>'
        '<button type=button data-filter=all aria-pressed=true>All</button>'
        '<button type=button data-filter=undecided aria-pressed=false>Undecided</button></span>'
        '<button type=button id=copy class=primary>Copy JSONL</button></div>'
        '<p id=status role=status class=keys></p>'
        '<textarea id=out readonly hidden aria-label="Exported JSONL"></textarea>'
        f'<div class=grid>{"".join(cards_html)}</div>'
        f"</div><script>{SCRIPT}</script></html>"
    )
