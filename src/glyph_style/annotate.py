"""Generate a self-contained single-card Quiz UI for CJK script/typeface annotation (書體辨識).

Follows Glyph Atlas's design-system tokens (light and dark schemes) with a centered specimen
card, large Chinese script-style choice buttons (1–9, 0), instant quiz advance, undo,
optional fine-subtype refinement, JSONL export, and direct `/atlas/styles` reflection back
to Glyph Atlas.
"""
# ruff: noqa: E501
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
from collections import defaultdict
from importlib import resources
from pathlib import Path

from PIL import Image

from .schema import Sample
from .taxonomy import StyleTaxonomy, default_taxonomy

THUMB_PX = 320

#: Short, high-legibility Chinese display glyphs for the 10 coarse styles.
#: `seal` uses U+3DD16 (Small Seal form of 篆) rendered with the embedded OFL Sealie sample font.
SHORT_ZH: dict[str, str] = {
    "oracle": "甲骨",
    "bronze": "金文",
    "seal": "\U0003dd16",
    "clerical": "隸",
    "regular": "楷",
    "running": "行",
    "cursive": "草",
    "fangsong": "仿宋",
    "ming": "宋明",
    "gothic": "黑",
}

GOOGLE_FONT_LINKS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=LXGW+WenKai+TC:wght@700&text=%E6%A5%B7&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Zhi+Mang+Xing&text=%E8%A1%8C&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Liu+Jian+Mao+Cao&text=%E8%8D%89&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Ma+Shan+Zheng&text=%E9%9A%B8&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+TC:wght@400;700&text=%E7%94%B2%E9%AA%A8%E9%87%91%E6%96%87%E4%BB%BF%E5%AE%8B%E6%98%8E&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@700&text=%E9%BB%91&display=swap">'
)


def _seal_font_css() -> str:
    data = resources.files("glyph_style.data.fonts").joinpath("seal-sample.woff2").read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return (
        "@font-face{"
        'font-family:"SealieSample";'
        f'src:url("data:font/woff2;base64,{b64}") format("woff2");'
        "font-display:swap;"
        "unicode-range:U+3DD16;"
        "}"
    )

AUX_ZH: dict[str, str] = {
    "illegible": "模糊",
    "non_han": "非漢字",
    "mixed": "混合",
    "unassessed": "未判定",
}

CSS = """
:root {
  color-scheme: light dark;
  --paper: light-dark(#fafafa, #121215);
  --surface: light-dark(#ffffff, #1b1b1f);
  --surface-sunken: light-dark(#f1f1f3, #232329);
  --surface-subtle: light-dark(#f7f7f8, #202025);
  --ink: light-dark(#19191c, #e6e6ea);
  --muted: light-dark(#77777f, #9d9da6);
  --faint: light-dark(#a0a0a7, #7d7d88);
  --line: light-dark(#e3e3e7, #2e2e35);
  --line-strong: light-dark(#a6a6ae, #646470);
  --accent: light-dark(#6356e5, #9c92ff);
  --accent-solid: light-dark(#6356e5, #6356e5);
  --accent-solid-hover: light-dark(#5144ce, #5144ce);
  --accent-light: light-dark(#eeebff, rgb(156 146 255 / 14%));
  --accent-hover: light-dark(#f6f4ff, rgb(156 146 255 / 9%));
  --on-color: #ffffff;
  --good: light-dark(#458665, #82cda3);
  --wrong: light-dark(#be3d49, #ff929f);
  --scan-paper: #ffffff;
  --shadow: light-dark(0 6px 24px rgb(0 0 0 / 6%), 0 8px 28px rgb(0 0 0 / 35%));
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0;
  min-height: 100dvh;
  background: var(--paper);
  color: var(--ink);
  font: 14px/1.45 Inter, "Noto Sans CJK TC", "Noto Sans TC", "PingFang TC", "Hiragino Sans", "Noto Sans JP", system-ui, sans-serif;
  display: flex;
  flex-direction: column;
}
button, input, select { font: inherit; color: inherit; }
button { cursor: pointer; touch-action: manipulation; }

.topbar {
  height: 68px;
  padding: 0 clamp(16px, 4.4vw, 56px);
  display: flex;
  align-items: center;
  gap: 20px;
  border-bottom: 1px solid var(--line);
  background: var(--paper);
}
.brand { display: flex; align-items: baseline; gap: 12px; }
.brand h1 {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: .12em;
  font-family: "Noto Serif CJK TC", "Songti TC", "Shippori Mincho", "Noto Serif JP", serif;
}
.brand span { font-size: 11px; color: var(--muted); letter-spacing: .04em; }
.progress-wrap {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 12px;
}
.progress-track {
  width: clamp(90px, 16vw, 200px);
  height: 5px;
  background: var(--surface-sunken);
  border-radius: 999px;
  overflow: hidden;
}
.progress-fill {
  height: 100%;
  width: 0%;
  background: var(--accent-solid);
  border-radius: 999px;
  transition: width .2s ease;
}
.progress-count {
  font-size: 12px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  min-width: 52px;
}
.save-badge {
  font-size: 11px;
  color: var(--good);
  white-space: nowrap;
}
.save-badge.err { color: var(--wrong); }
.top-btn {
  padding: 7px 14px;
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--surface);
  font-size: 12px;
  font-weight: 500;
}
.top-btn:hover:not(:disabled) { border-color: var(--line-strong); }
.top-btn:disabled { opacity: .4; cursor: default; }
.top-btn.primary {
  background: var(--accent-solid);
  border-color: var(--accent-solid);
  color: var(--on-color);
}
.top-btn.primary:hover:not(:disabled) {
  background: var(--accent-solid-hover);
  border-color: var(--accent-solid-hover);
}

.stage {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 28px 16px 40px;
  gap: 24px;
}

.specimen {
  width: min(340px, 92vw);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px 18px 16px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.specimen-frame {
  width: 100%;
  aspect-ratio: 1;
  background: var(--surface-sunken);
  border: 1px solid var(--line);
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  padding: 10px;
}
.specimen-frame img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}
.specimen-meta {
  border-top: 1px solid var(--line);
  padding-top: 12px;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
}
.specimen-char {
  font-size: 32px;
  line-height: 1;
  font-weight: 600;
  font-family: "Noto Serif CJK TC", "Songti TC", "Noto Serif JP", serif;
}
.specimen-info {
  text-align: right;
  font-size: 11px;
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.choices {
  width: min(760px, 96vw);
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
}
.choice {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  min-height: 92px;
  padding: 14px 8px 12px;
  background: var(--surface);
  border: 1.5px solid var(--line);
  border-radius: 10px;
  transition: border-color .14s, background .14s, transform .08s;
}
.choice:hover {
  border-color: var(--accent);
  background: var(--accent-hover);
}
.choice:active { transform: scale(0.98); }
.choice.chosen {
  border-color: var(--accent);
  background: var(--accent-light);
}
.choice.alt {
  border-color: var(--good);
  border-style: dashed;
}
.choice:disabled {
  opacity: .32;
  cursor: not-allowed;
}
.choice.initial {
  border-style: dashed;
  border-color: var(--accent);
}
.choice .key {
  position: absolute;
  top: 7px;
  left: 8px;
  min-width: 18px;
  height: 18px;
  padding: 0 4px;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--surface-subtle);
  color: var(--muted);
  font: 10px/16px ui-monospace, SFMono-Regular, Menlo, monospace;
  text-align: center;
}
.choice .zh {
  font-size: 32px;
  font-weight: 700;
  line-height: 1.15;
  letter-spacing: .04em;
  font-family: "Noto Serif TC", "Noto Serif CJK TC", "Songti TC", serif;
}
.choice[data-style="oracle"] .zh {
  font-family: "Jiaguwen", "Noto Serif TC", "Noto Serif CJK TC", serif;
  font-weight: 400;
  letter-spacing: .08em;
}
.choice[data-style="bronze"] .zh {
  font-family: "Jinwen", "Noto Serif TC", "Noto Serif CJK TC", serif;
  font-weight: 700;
}
.choice[data-style="seal"] .zh {
  font-family: "SealieSample", "Noto Serif TC", serif;
  font-size: 36px;
  font-weight: 400;
}
.choice[data-style="clerical"] .zh {
  font-family: "LiSu", "隸書", "STLiti", "Ma Shan Zheng", serif;
  font-size: 36px;
  font-weight: 400;
}
.choice[data-style="regular"] .zh {
  font-family: "LXGW WenKai TC", "DFKai-SB", "標楷體", "KaiTi", "楷体", serif;
  font-size: 34px;
}
.choice[data-style="running"] .zh {
  font-family: "Zhi Mang Xing", "STXingkai", "HGSGyoshotai", cursive;
  font-size: 38px;
  font-weight: 400;
}
.choice[data-style="cursive"] .zh {
  font-family: "Liu Jian Mao Cao", "Long Cang", cursive;
  font-size: 38px;
  font-weight: 400;
}
.choice[data-style="fangsong"] .zh {
  font-family: "FangSong", "STFangsong", "仿宋", "Noto Serif TC", serif;
  font-weight: 400;
}
.choice[data-style="ming"] .zh {
  font-family: "Noto Serif TC", "Noto Serif CJK TC", "Shippori Mincho", "SimSun", serif;
  font-weight: 700;
}
.choice[data-style="gothic"] .zh {
  font-family: "Noto Sans TC", "Noto Sans CJK TC", "SimHei", sans-serif;
  font-weight: 700;
}
.choice .en {
  font-size: 11px;
  color: var(--muted);
}

.subtypes {
  width: min(760px, 96vw);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 34px;
}
.subtypes-label {
  font-size: 12px;
  color: var(--muted);
}
.sub-pill {
  padding: 5px 12px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface);
  font-size: 12px;
}
.sub-pill:hover, .sub-pill.active {
  border-color: var(--accent);
  background: var(--accent-light);
  color: var(--accent);
  font-weight: 600;
}

.triage {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}
.triage button {
  padding: 7px 14px;
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--surface);
  color: var(--muted);
  font-size: 13px;
}
.triage button:hover { border-color: var(--line-strong); color: var(--ink); }
.triage button.chosen {
  border-color: var(--wrong);
  color: var(--wrong);
}

.done-card {
  width: min(560px, 94vw);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 28px 24px;
  box-shadow: var(--shadow);
  text-align: center;
  display: grid;
  gap: 16px;
}
.done-card h2 {
  margin: 0;
  font-size: 24px;
  font-family: "Noto Serif CJK TC", "Songti TC", serif;
}
.done-stats {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}
.stat-chip {
  padding: 5px 11px;
  border-radius: 999px;
  background: var(--surface-sunken);
  font-size: 13px;
}
.done-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 10px;
}

dialog {
  width: min(520px, 94vw);
  border: 1px solid var(--line);
  border-radius: 14px;
  background: var(--surface);
  color: var(--ink);
  padding: 22px;
  box-shadow: var(--shadow);
}
dialog::backdrop { background: rgb(0 0 0 / 45%); backdrop-filter: blur(2px); }
.modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
.modal-head h2 { margin: 0; font-size: 17px; }
.field { display: grid; gap: 6px; margin-bottom: 14px; text-align: left; }
.field label { font-size: 12px; color: var(--muted); }
.field input {
  padding: 9px 11px;
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--paper);
}
.modal-actions { display: flex; flex-wrap: wrap; gap: 8px; }
.status-msg { font-size: 12px; color: var(--muted); margin-top: 10px; min-height: 18px; }

.toast {
  position: fixed;
  bottom: 22px;
  left: 50%;
  transform: translateX(-50%);
  background: var(--ink);
  color: var(--paper);
  padding: 9px 18px;
  border-radius: 999px;
  font-size: 13px;
  opacity: 0;
  pointer-events: none;
  transition: opacity .18s;
}
.toast.show { opacity: 1; }

@media (max-width: 720px) {
  .choices { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .choice { min-height: 76px; }
  .choice .zh { font-size: 26px; }
  .choice .key { display: none; }
  .brand span { display: none; }
}
"""

SCRIPT = r"""
const DATA = JSON.parse(document.querySelector('#quiz-data').textContent);
const KEY = 'glyph-style-quiz:' + DATA.digest;
const state = { index: 0, answers: {}, alts: {}, pendingAlt: '', annotator: DATA.annotator || '', atlasUrl: DATA.atlasUrl || '' };

function loadState() {
  if (DATA.autoSave) {
    state.answers = { ...(DATA.initialAnswers || {}) };
    const firstOpen = DATA.samples.findIndex(s => !state.answers[s.id]);
    state.index = firstOpen === -1 ? DATA.samples.length : firstOpen;
    return;
  }
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || '{}');
    if (saved.answers) state.answers = saved.answers;
    if (typeof saved.index === 'number') state.index = Math.max(0, Math.min(saved.index, DATA.samples.length));
    if (saved.annotator) state.annotator = saved.annotator;
    if (saved.atlasUrl) state.atlasUrl = saved.atlasUrl;
  } catch {}
}

function saveState() {
  if (DATA.autoSave) return;
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {}
}

async function persistAnswer(sample, styleId, styleAlt) {
  if (!DATA.autoSave) return;
  const badge = document.querySelector('#save-badge');
  badge.textContent = '儲存中…';
  badge.classList.remove('err');
  try {
    const res = await fetch('/api/answer', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ id: sample.id, style: styleId, style_alt: styleAlt || '', annotator: state.annotator, record: sample.record }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.json();
    badge.textContent = `已自動儲存 (${body.saved})`;
  } catch (err) {
    badge.textContent = `儲存失敗 (${err.message})`;
    badge.classList.add('err');
  }
}

let toastTimer = null;
function toast(msg) {
  const el = document.querySelector('#toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 1800);
}

function answeredCount() {
  return Object.keys(state.answers).length;
}

function renderProgress() {
  const n = answeredCount(), total = DATA.samples.length;
  document.querySelector('#progress-fill').style.width = total ? `${(n / total) * 100}%` : '0%';
  document.querySelector('#progress-count').textContent = `${n} / ${total}`;
  document.querySelector('#undo-btn').disabled = state.index === 0;
}

function renderSubtypes(sample, currentStyle) {
  const bar = document.querySelector('#subtypes');
  const coarse = currentStyle ? currentStyle.split('/')[0] : '';
  const subs = DATA.subtypes[coarse] || [];
  if (!subs.length) { bar.innerHTML = ''; return; }
  const btns = subs.map(s =>
    `<button type="button" class="sub-pill${currentStyle === s.id ? ' active' : ''}" data-sub="${s.id}">${s.zh || s.en}</button>`
  ).join('');
  bar.innerHTML = `<span class="subtypes-label">細分：</span>${btns}`;
}

function render() {
  renderProgress();
  const stage = document.querySelector('#quiz-stage');
  const done = document.querySelector('#done-card');
  if (state.index >= DATA.samples.length) {
    stage.hidden = true;
    done.hidden = false;
    const counts = {};
    for (const v of Object.values(state.answers)) counts[v] = (counts[v] || 0) + 1;
    document.querySelector('#done-stats').innerHTML = Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([k, n]) => `<span class="stat-chip">${DATA.labels[k] || k} · ${n}</span>`)
      .join('') || '<span class="stat-chip">尚未標註</span>';
    return;
  }
  stage.hidden = false;
  done.hidden = true;
  const sample = DATA.samples[state.index];
  const current = state.answers[sample.id] || '';
  const currentAlt = state.pendingAlt || state.alts[sample.id] || '';
  const currentCoarse = current ? current.split('/')[0] : '';
  const isWoodblock = (sample.production || '').startsWith('printed/woodblock');
  document.querySelector('#spec-img').src = sample.src;
  document.querySelector('#spec-img').alt = sample.char;
  document.querySelector('#spec-char').textContent = sample.char;
  const altTag = currentAlt ? ` · 副:${DATA.labels[currentAlt] || currentAlt}` : '';
  document.querySelector('#spec-info').textContent = `${state.index + 1}/${DATA.samples.length} · ${sample.group}${altTag}`;

  for (const btn of document.querySelectorAll('.choice')) {
    const val = btn.dataset.style;
    btn.disabled = isWoodblock && val === 'fangsong';
    btn.classList.toggle('chosen', currentCoarse === val);
    btn.classList.toggle('alt', currentAlt === val);
    btn.classList.toggle('initial', !DATA.blind && sample.initialCoarse === val);
  }
  for (const btn of document.querySelectorAll('.triage button[data-aux]')) {
    btn.classList.toggle('chosen', current === btn.dataset.aux);
  }
  renderSubtypes(sample, current);
}

function setPendingAlt(styleId) {
  if (state.index >= DATA.samples.length) return;
  state.pendingAlt = state.pendingAlt === styleId ? '' : styleId;
  if (state.pendingAlt) toast(`已設副書體：${DATA.labels[styleId] || styleId}，請按主書體`);
  render();
}

function pick(styleId, advance = true) {
  if (state.index >= DATA.samples.length) return;
  const sample = DATA.samples[state.index];
  const primaryCoarse = styleId.split('/')[0];
  let alt = state.pendingAlt || state.alts[sample.id] || '';
  if (alt && !(DATA.adjacency[primaryCoarse] || []).includes(alt)) alt = '';
  state.answers[sample.id] = styleId;
  if (alt) state.alts[sample.id] = alt; else delete state.alts[sample.id];
  state.pendingAlt = '';
  if (advance) state.index = Math.min(state.index + 1, DATA.samples.length);
  saveState();
  persistAnswer(sample, styleId, alt);
  render();
}

function skip() {
  if (state.index >= DATA.samples.length) return;
  state.index = Math.min(state.index + 1, DATA.samples.length);
  saveState();
  render();
}

function undo() {
  if (state.index > 0) {
    state.index -= 1;
    saveState();
    render();
  }
}

function buildJsonl() {
  const lines = [];
  for (const sample of DATA.samples) {
    const style = state.answers[sample.id];
    if (!style) continue;
    const rec = { ...sample.record, style, label_source: 'human-crop' };
    if (state.alts[sample.id]) rec.style_alt = state.alts[sample.id];
    if (state.annotator) rec.annotator = state.annotator;
    lines.push(JSON.stringify(rec));
  }
  return lines.length ? lines.join('\n') + '\n' : '';
}

function buildAtlasBatches() {
  const byStyle = {};
  let skipped = 0;
  for (const sample of DATA.samples) {
    const style = state.answers[sample.id];
    if (!style) continue;
    const coarse = style.split('/')[0];
    const mapped = DATA.atlasMap[coarse];
    if (!mapped) { skipped += 1; continue; }
    (byStyle[mapped] ||= []).push({ id: sample.id });
  }
  const batches = [];
  for (const [style, crops] of Object.entries(byStyle)) {
    for (let i = 0; i < crops.length; i += 48) {
      batches.push({ id: crypto.randomUUID(), style, crops: crops.slice(i, i + 48) });
    }
  }
  return { batches, skipped };
}

function downloadFile(name, text, mime) {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

document.querySelector('.choices').addEventListener('click', e => {
  const btn = e.target.closest('.choice');
  if (btn) pick(btn.dataset.style, true);
});

document.querySelector('#subtypes').addEventListener('click', e => {
  const btn = e.target.closest('.sub-pill');
  if (btn) pick(btn.dataset.sub, false);
});

document.querySelector('.triage').addEventListener('click', e => {
  const aux = e.target.closest('button[data-aux]');
  if (aux) { pick(aux.dataset.aux, true); return; }
  if (e.target.closest('#skip-btn')) skip();
});

document.querySelector('#undo-btn').addEventListener('click', undo);
document.querySelector('#review-again').addEventListener('click', () => { state.index = 0; saveState(); render(); });

const dialog = document.querySelector('#export-dialog');
function openExport() {
  document.querySelector('#annotator-input').value = state.annotator;
  document.querySelector('#atlas-url-input').value = state.atlasUrl;
  document.querySelector('#sync-status').textContent = '';
  dialog.showModal();
}
document.querySelector('#export-btn').addEventListener('click', openExport);
document.querySelector('#done-export').addEventListener('click', openExport);
document.querySelector('#close-dialog').addEventListener('click', () => dialog.close());
document.querySelector('#annotator-input').addEventListener('input', e => { state.annotator = e.target.value.trim(); saveState(); });
document.querySelector('#atlas-url-input').addEventListener('input', e => { state.atlasUrl = e.target.value.trim(); saveState(); });

document.querySelector('#dl-jsonl').addEventListener('click', () => {
  const text = buildJsonl();
  if (!text) { toast('尚未標註任何字形'); return; }
  downloadFile('annotations.jsonl', text, 'application/x-ndjson');
  toast('已下載 annotations.jsonl');
});

document.querySelector('#dl-atlas').addEventListener('click', () => {
  const { batches, skipped } = buildAtlasBatches();
  if (!batches.length) { toast('無可對應至 Glyph Atlas 的標註'); return; }
  downloadFile('atlas-styles.json', JSON.stringify(batches, null, 2) + '\n', 'application/json');
  toast(`已匯出 ${batches.length} 批 Glyph Atlas 資料（略過 ${skipped} 筆未對應）`);
});

document.querySelector('#sync-atlas').addEventListener('click', async () => {
  const base = state.atlasUrl.replace(/\/+$/, '');
  const status = document.querySelector('#sync-status');
  if (!base) { status.textContent = '請先填入 Glyph Atlas 網址（例如 https://glyphatlas.org 或本機 dev 伺服器）。'; return; }
  const { batches, skipped } = buildAtlasBatches();
  if (!batches.length) { status.textContent = '無可同步至 Glyph Atlas 的標註。'; return; }
  status.textContent = `正在同步 ${batches.length} 批至 ${base}/atlas/styles …`;
  let saved = 0, refused = 0;
  try {
    for (const batch of batches) {
      const res = await fetch(`${base}/atlas/styles`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(batch),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.json();
      saved += (body.crops || []).length;
      refused += (body.refused || []).length;
    }
    status.textContent = `同步完成：寫入 ${saved} 筆，拒絕 ${refused} 筆，略過未對應 ${skipped} 筆。`;
  } catch (err) {
    status.textContent = `同步失敗（${err.message}）。可改用「下載 Glyph Atlas JSON」搭配 CLI sync-atlas。`;
  }
});

document.addEventListener('keydown', e => {
  if (dialog.open) return;
  if (e.target instanceof Element && e.target.matches('input,textarea,select')) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const choices = [...document.querySelectorAll('.choice')];
  const digitMatch = /^Digit([0-9])$/.exec(e.code);
  const digit = digitMatch ? digitMatch[1] : (/^[0-9]$/.test(e.key) ? e.key : null);
  if (digit !== null) {
    const idx = digit === '0' ? 9 : Number(digit) - 1;
    const target = choices[idx];
    if (target && !target.disabled) {
      if (e.shiftKey) setPendingAlt(target.dataset.style);
      else pick(target.dataset.style, true);
    }
  } else if (e.key === 'Backspace' || e.key === 'ArrowLeft') {
    undo();
  } else if (e.key === ' ' || e.key === 'ArrowRight') {
    skip();
  } else return;
  e.preventDefault();
});

loadState();
render();
"""


def select_stratified(
    samples: list[Sample],
    limit: int,
    *,
    taxonomy: StyleTaxonomy | None = None,
    seed: int = 0,
) -> list[Sample]:
    """Deterministically shuffle and select up to `limit` samples balanced across coarse styles."""
    if not samples:
        return []
    tax = taxonomy or default_taxonomy()
    buckets: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        key = tax.to_coarse(sample.style) if tax.is_valid(sample.style, allow_auxiliary=True) else "other"
        buckets[key].append(sample)

    for key in buckets:
        buckets[key].sort(key=lambda s: hashlib.sha1(f"{seed}:{s.id}".encode()).hexdigest())

    ordered_keys = sorted(buckets)
    selected: list[Sample] = []
    target = len(samples) if limit <= 0 else min(limit, len(samples))
    idx = 0
    while len(selected) < target:
        added = False
        for key in ordered_keys:
            if idx < len(buckets[key]) and len(selected) < target:
                selected.append(buckets[key][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _thumbnail_data_uri(image_path: Path, *, max_edge: int = THUMB_PX) -> str:
    with Image.open(image_path) as img:
        copy = img.convert("RGB") if img.mode not in ("L", "RGB") else img.copy()
        copy.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        copy.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_annotation_page(
    samples: list[Sample],
    base_dir: Path,
    *,
    taxonomy: StyleTaxonomy | None = None,
    title: str = "書體辨識",
    embed_images: bool = True,
    blind: bool = True,
    annotator: str = "",
    atlas_url: str = "",
    auto_save: bool = False,
    initial_answers: dict[str, str] | None = None,
) -> str:
    """Render a self-contained single-card Quiz HTML page for `samples`."""
    tax = taxonomy or default_taxonomy()
    coarse_entries = list(tax.coarse)
    subtypes_map = {
        entry.id: [{"id": sub.id, "zh": sub.zh, "en": sub.en} for sub in tax.subtypes_of(entry.id)]
        for entry in coarse_entries
    }
    labels_map = {
        **{e.id: SHORT_ZH.get(e.id, e.zh or e.en) for e in coarse_entries},
        **{e.id: e.zh or e.en for e in tax.fine},
        **{e.id: AUX_ZH.get(e.id, e.en) for e in tax.auxiliary},
    }
    digest = hashlib.sha256(json.dumps([s.id for s in samples]).encode()).hexdigest()[:16]

    payload_samples = []
    for sample in samples:
        img_path = (base_dir / sample.image).resolve()
        src = _thumbnail_data_uri(img_path) if embed_images and img_path.is_file() else sample.image
        rec = sample.to_dict()
        initial_coarse = (
            ""
            if blind
            else (tax.to_coarse(sample.style) if tax.is_valid(sample.style, allow_auxiliary=True) else "")
        )
        if blind:
            rec.pop("style", None)
        payload_samples.append(
            {
                "id": sample.id,
                "src": src,
                "char": sample.han or sample.character or "？",
                "group": sample.group_id or sample.corpus or sample.id,
                "production": sample.production,
                "initialCoarse": initial_coarse,
                "record": rec,
            }
        )

    quiz_data = {
        "digest": digest,
        "blind": blind,
        "annotator": annotator,
        "atlasUrl": atlas_url,
        "autoSave": auto_save,
        "initialAnswers": initial_answers or {},
        "samples": payload_samples,
        "subtypes": subtypes_map,
        "adjacency": {k: sorted(v) for k, v in tax.adjacency.items()},
        "labels": labels_map,
        "atlasMap": {e.id: tax.to_glyph_atlas(e.id) for e in coarse_entries},
    }

    esc = html.escape
    choice_buttons = "".join(
        f'<button type="button" class="choice" data-style="{esc(entry.id)}">'
        f'<span class="key">{"0" if idx == 10 else idx}</span>'
        f'<span class="zh">{esc(SHORT_ZH.get(entry.id, entry.zh or entry.en))}</span>'
        f'<span class="en">{esc(entry.en.split(" ")[0])}</span>'
        f"</button>"
        for idx, entry in enumerate(coarse_entries, start=1)
    )
    triage_buttons = "".join(
        f'<button type="button" data-aux="{esc(aux.id)}">{esc(AUX_ZH.get(aux.id, aux.en))}</button>'
        for aux in tax.auxiliary
        if aux.id != "unassessed"
    )
    data_json = json.dumps(quiz_data, ensure_ascii=False).replace("</", "<\\/")

    return (
        "<!doctype html><html lang=\"zh-Hant\"><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{esc(title)} — glyph-style</title>"
        f"{GOOGLE_FONT_LINKS}"
        f"<style>{_seal_font_css()}{CSS}</style>"
        "<header class=\"topbar\">"
        f"<div class=\"brand\"><h1>{esc(title)}</h1><span>CJK Script &amp; Typeface Quiz</span></div>"
        "<div class=\"progress-wrap\">"
        "<div class=\"progress-track\"><div class=\"progress-fill\" id=\"progress-fill\"></div></div>"
        "<span class=\"progress-count\" id=\"progress-count\">0 / 0</span>"
        f'<span class="save-badge" id="save-badge">{"自動儲存就緒" if auto_save else ""}</span>'
        "<button type=\"button\" class=\"top-btn\" id=\"undo-btn\">上一個</button>"
        "<button type=\"button\" class=\"top-btn primary\" id=\"export-btn\">匯出 / 同步</button>"
        "</div></header>"
        "<main class=\"stage\">"
        "<div id=\"quiz-stage\" style=\"display:contents\">"
        "<section class=\"specimen\">"
        "<div class=\"specimen-frame\"><img id=\"spec-img\" src=\"\" alt=\"\"></div>"
        "<div class=\"specimen-meta\"><span class=\"specimen-char\" id=\"spec-char\"></span>"
        "<span class=\"specimen-info\" id=\"spec-info\"></span></div>"
        "</section>"
        f"<section class=\"choices\" aria-label=\"書體選項\">{choice_buttons}</section>"
        "<div class=\"subtypes\" id=\"subtypes\"></div>"
        f"<div class=\"triage\">{triage_buttons}<button type=\"button\" id=\"skip-btn\">跳過</button></div>"
        "</div>"
        "<section class=\"done-card\" id=\"done-card\" hidden>"
        "<h2>本輪標註完成</h2>"
        "<div class=\"done-stats\" id=\"done-stats\"></div>"
        "<div class=\"done-actions\">"
        "<button type=\"button\" class=\"top-btn\" id=\"review-again\">重新檢視</button>"
        "<button type=\"button\" class=\"top-btn primary\" id=\"done-export\">匯出或同步至 Glyph Atlas</button>"
        "</div></section>"
        "</main>"
        "<dialog id=\"export-dialog\">"
        "<div class=\"modal-head\"><h2>匯出標註與同步至 Glyph Atlas</h2>"
        "<button type=\"button\" class=\"top-btn\" id=\"close-dialog\">關閉</button></div>"
        "<div class=\"field\"><label for=\"annotator-input\">標註者代號（選填）</label>"
        "<input id=\"annotator-input\" type=\"text\" placeholder=\"handle\"></div>"
        "<div class=\"field\"><label for=\"atlas-url-input\">Glyph Atlas 網址（直接同步 /atlas/styles 用）</label>"
        "<input id=\"atlas-url-input\" type=\"url\" placeholder=\"https://glyphatlas.org\"></div>"
        "<div class=\"modal-actions\">"
        "<button type=\"button\" class=\"top-btn primary\" id=\"dl-jsonl\">下載 annotations.jsonl</button>"
        "<button type=\"button\" class=\"top-btn\" id=\"dl-atlas\">下載 Glyph Atlas JSON</button>"
        "<button type=\"button\" class=\"top-btn\" id=\"sync-atlas\">同步至 Glyph Atlas</button>"
        "</div>"
        "<div class=\"status-msg\" id=\"sync-status\" role=\"status\"></div>"
        "</dialog>"
        "<div class=\"toast\" id=\"toast\" role=\"status\"></div>"
        f"<script id=\"quiz-data\" type=\"application/json\">{data_json}</script>"
        f"<script>{SCRIPT}</script></html>"
    )
