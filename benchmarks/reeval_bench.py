"""Auto-saving crop-level re-evaluation quiz bench for `glyph-style` benchmarks.

Serves suspect / model-disagreement crops from `suspects.jsonl` with a keyboard-first
quiz UI that auto-saves every decision directly to `decisions.jsonl` and `overrides.json`
(zero copy-paste, zero manual downloads).

Usage:
    devrun python3 benchmarks/reeval_bench.py \
      --bench-dir artifacts/glyph-style-bench-v1 \
      --work-dir ~/.local/share/show/pages/glyph-style-demo/reeval-v1 \
      --port 8794
"""
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import os
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

STYLES: tuple[tuple[str, str, str], ...] = (
    ("1", "regular", "楷書"),
    ("2", "running", "行書"),
    ("3", "cursive", "草書"),
    ("4", "clerical", "隸書"),
    ("5", "seal", "篆書"),
    ("6", "ming", "宋明"),
    ("7", "fangsong", "仿宋"),
    ("8", "gothic", "黑體"),
)
VALID_DECISIONS = frozenset({k for _, k, _ in STYLES} | {"exclude", "skip", ""})


class ReevalStore:
    """Thread-safe append-only JSONL + atomic overrides.json store."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.jsonl_path = work_dir / "decisions.jsonl"
        self.overrides_path = work_dir / "overrides.json"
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
                cid = rec.get("id")
                if not cid:
                    continue
                if rec.get("label"):
                    self._state[cid] = rec
                else:
                    self._state.pop(cid, None)

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {cid: rec["label"] for cid, rec in self._state.items() if rec.get("label")}

    def record(self, cid: str, label: str, *, current: str = "", pred: str = "") -> dict:
        if label not in VALID_DECISIONS:
            return {"ok": False, "error": f"invalid label: {label}"}
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            rec = {"ts": now, "id": cid, "label": label, "current": current, "pred": pred}
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if label:
                self._state[cid] = rec
            else:
                self._state.pop(cid, None)
            tmp = self.overrides_path.with_suffix(".json.tmp")
            payload = {
                "updated_at": now,
                "counts": {
                    "total": len(self._state),
                    "excluded": sum(1 for r in self._state.values() if r["label"] == "exclude"),
                    "skipped": sum(1 for r in self._state.values() if r["label"] == "skip"),
                    "changed": sum(
                        1
                        for r in self._state.values()
                        if r["label"] not in ("exclude", "skip") and r["label"] != r.get("current")
                    ),
                },
                "overrides": {k: v["label"] for k, v in self._state.items() if v["label"] != "skip"},
            }
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.overrides_path)
            return {"ok": True, **payload["counts"]}


HTML_PAGE = """<!doctype html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>字樣重審工作台 — glyph-style-bench-v1</title>
<style>
:root{
  color-scheme:light dark;
  --bg:#fafafa;--sf:#ffffff;--sf2:#f3f3f6;--ink:#19191c;--mut:#73717e;--ln:#e3e2e9;
  --ac:#6356e5;--ac-bg:rgba(99,86,229,.10);--ok:#2e6b45;--ok-bg:rgba(46,107,69,.11);
  --warn:#996c1f;--warn-bg:rgba(153,108,31,.11);--bad:#a0432a;--bad-bg:rgba(160,67,42,.11);
}
:root[data-theme="dark"]{
  --bg:#121215;--sf:#1b1b1f;--sf2:#24242a;--ink:#e6e6ea;--mut:#9d9da6;--ln:#2e2e35;
  --ac:#8b82f6;--ac-bg:rgba(139,130,246,.16);--ok:#62c588;--ok-bg:rgba(98,197,136,.14);
  --warn:#e0a84b;--warn-bg:rgba(224,168,75,.14);--bad:#f0a58c;--bad-bg:rgba(240,165,140,.14);
}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:var(--ln) transparent}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--ln);border-radius:3px}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Inter,"Noto Sans TC","Noto Sans CJK TC",system-ui,sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:18px 18px 48px}
.top{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.mark{width:20px;height:20px;display:grid;grid-template-columns:1fr 1fr;gap:2.5px}
.mark i{display:block;background:var(--ink);border-radius:1.5px}
.mark i:nth-child(2){background:var(--ac)}
h1{margin:0;font-size:19px;font-weight:700}
.bar{position:sticky;top:0;z-index:10;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--ln);padding:10px 0 9px;margin-bottom:16px}
.bar-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;background:var(--ok-bg);color:var(--ok)}
.pill.saving{background:var(--ac-bg);color:var(--ac)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.tabs{display:inline-flex;gap:3px;background:var(--sf2);padding:3px;border-radius:8px;border:1px solid var(--ln)}
.tabs button{border:0;background:transparent;color:var(--mut);padding:4px 9px;border-radius:6px;font-size:12px;font-weight:500;cursor:pointer}
.tabs button.active{background:var(--sf);color:var(--ink);box-shadow:0 1px 2px rgba(0,0,0,.06)}
.spacer{flex:1}
.btn{padding:5px 11px;border:1px solid var(--ln);border-radius:7px;background:var(--sf);color:var(--ink);cursor:pointer;font-size:12px;font-weight:500}
.btn:hover:not(:disabled){border-color:var(--ac);color:var(--ac)}
.btn:disabled{opacity:.45;cursor:default}
.prog{height:3px;background:var(--ln);border-radius:999px;margin-top:8px;overflow:hidden}
.prog-fill{height:100%;width:0%;background:var(--ac);transition:width .18s ease}
.stage{background:var(--sf);border:1px solid var(--ln);border-radius:14px;padding:22px;display:grid;grid-template-columns:250px 1fr;gap:24px;align-items:start}
@media(max-width:720px){.stage{grid-template-columns:1fr}}
.img-col{display:flex;flex-direction:column;gap:10px;align-items:center}
.crop-frame{width:236px;height:236px;background:#f7f6f2;border:1px solid var(--ln);border-radius:10px;display:flex;align-items:center;justify-content:center;padding:10px;overflow:hidden}
.crop-frame img{max-width:100%;max-height:100%;object-fit:contain}
.crop-meta{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--mut);text-align:center;word-break:break-all}
.split-badge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:600;background:var(--ac-bg);color:var(--ac);margin-right:4px}
.info-col{display:flex;flex-direction:column;gap:14px}
.compare{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.tag{padding:5px 11px;border-radius:8px;font-size:13px;font-weight:600}
.tag.cur{background:var(--warn-bg);color:var(--warn)}
.tag.pred{background:var(--ac-bg);color:var(--ac)}
.tag.saved{background:var(--ok-bg);color:var(--ok)}
.tag.excl{background:var(--bad-bg);color:var(--bad)}
.bars{display:grid;gap:6px}
.prob-row{display:grid;grid-template-columns:76px 1fr 44px;gap:8px;align-items:center;font-size:12px}
.prob-track{height:7px;background:var(--sf2);border-radius:999px;overflow:hidden}
.prob-fill{height:100%;background:var(--ac);border-radius:999px}
.quick-acts{display:flex;flex-wrap:wrap;gap:8px}
.qbtn{padding:8px 14px;border-radius:9px;border:1px solid var(--ln);background:var(--sf2);color:var(--ink);font-size:13px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.qbtn.pri{background:var(--ac);border-color:var(--ac);color:#fff}
.qbtn.ok{background:var(--ok-bg);border-color:var(--ok);color:var(--ok)}
.qbtn.bad{background:var(--bad-bg);border-color:var(--bad);color:var(--bad)}
.styles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}
.sbtn{padding:7px 8px;border:1px solid var(--ln);border-radius:8px;background:var(--bg);color:var(--ink);cursor:pointer;font-size:13px;font-weight:500;display:flex;align-items:center;gap:6px}
.sbtn:hover{border-color:var(--ac)}
.sbtn.on{background:var(--ac);border-color:var(--ac);color:#fff;font-weight:600}
kbd{font:600 10px ui-monospace,monospace;padding:1px 5px;border:1px solid currentColor;border-radius:4px;opacity:.75}
.nav-row{display:flex;justify-content:space-between;align-items:center;margin-top:12px;font-size:12px;color:var(--mut)}
.empty{text-align:center;padding:56px 16px;color:var(--mut);background:var(--sf);border:1px solid var(--ln);border-radius:14px}
</style>
<div class="wrap">
  <div class="top">
    <span class="mark"><i></i><i></i><i></i><i></i></span>
    <h1>字樣重審工作台</h1>
    <span id="sub-txt" style="font-size:12px;color:var(--mut)"></span>
  </div>
  <div class="bar">
    <div class="bar-row">
      <span id="save-pill" class="pill"><span class="dot"></span><span id="save-txt">載入中…</span></span>
      <div class="tabs" id="filter-tabs">
        <button type="button" data-f="todo" class="active">待重審 (<span id="c-todo">0</span>)</button>
        <button type="button" data-f="test">僅Test (<span id="c-test">0</span>)</button>
        <button type="button" data-f="changed">已修正 (<span id="c-chg">0</span>)</button>
        <button type="button" data-f="exclude">已剔除 (<span id="c-exc">0</span>)</button>
        <button type="button" data-f="all">全部 (<span id="c-all">0</span>)</button>
      </div>
      <div class="spacer"></div>
      <button type="button" id="undo-btn" class="btn" disabled>復原 (u)</button>
      <button type="button" id="theme-btn" class="btn" title="切換深淺色">☀ / 🌙</button>
    </div>
    <div class="prog"><div id="prog-fill" class="prog-fill"></div></div>
  </div>
  <div id="stage-wrap"></div>
</div>
<script>
const ZH = {regular:'楷書',running:'行書',cursive:'草書',clerical:'隸書',seal:'篆書',ming:'宋明',fangsong:'仿宋',gothic:'黑體',exclude:'剔除(非單字/壞圖)',skip:'略過'};
const KEYS = {'1':'regular','2':'running','3':'cursive','4':'clerical','5':'seal','6':'ming','7':'fangsong','8':'gothic','x':'exclude','0':'skip','s':'skip'};
let allItems = [];
const decisions = new Map();
const undoStack = [];
let filter = 'todo';
let idx = 0;

function applyTheme(t){document.documentElement.dataset.theme=t;localStorage.setItem('reeval-theme',t);}
applyTheme(localStorage.getItem('reeval-theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light'));
document.querySelector('#theme-btn').onclick=()=>applyTheme(document.documentElement.dataset.theme==='dark'?'light':'dark');

function filtered(){
  return allItems.filter(it => {
    const d = decisions.get(it.id) || '';
    if (filter === 'todo') return !d;
    if (filter === 'test') return it.split === 'test' && !d;
    if (filter === 'changed') return d && d !== 'exclude' && d !== 'skip' && d !== it.current;
    if (filter === 'exclude') return d === 'exclude';
    return true;
  });
}

function updateCounts(){
  let todo=0, testTodo=0, chg=0, exc=0, done=0;
  for (const it of allItems){
    const d = decisions.get(it.id) || '';
    if (!d){ todo++; if (it.split==='test') testTodo++; }
    else {
      done++;
      if (d === 'exclude') exc++;
      else if (d !== 'skip' && d !== it.current) chg++;
    }
  }
  document.querySelector('#c-todo').textContent = todo;
  document.querySelector('#c-test').textContent = testTodo;
  document.querySelector('#c-chg').textContent = chg;
  document.querySelector('#c-exc').textContent = exc;
  document.querySelector('#c-all').textContent = allItems.length;
  document.querySelector('#prog-fill').style.width = `${allItems.length ? (done/allItems.length)*100 : 0}%`;
  document.querySelector('#undo-btn').disabled = undoStack.length === 0;
  document.querySelector('#save-pill').className = 'pill';
  document.querySelector('#save-txt').textContent = `已自動儲存 ${done} / ${allItems.length} 筆（修正 ${chg} · 剔除 ${exc}）`;
}

function render(){
  updateCounts();
  for (const b of document.querySelectorAll('#filter-tabs button')) b.classList.toggle('active', b.dataset.f === filter);
  const list = filtered();
  const wrap = document.querySelector('#stage-wrap');
  if (!list.length){
    wrap.innerHTML = '<div class="empty">此篩選目前沒有待重審字樣。</div>';
    return;
  }
  idx = Math.max(0, Math.min(idx, list.length - 1));
  const it = list[idx];
  const d = decisions.get(it.id) || '';
  const bars = it.top3.map(([k,v]) =>
    `<div class="prob-row"><span>${ZH[k]||k}</span><div class="prob-track"><div class="prob-fill" style="width:${(v*100).toFixed(1)}%"></div></div><span>${(v*100).toFixed(0)}%</span></div>`
  ).join('');
  const styleBtns = Object.entries({'1':'regular','2':'running','3':'cursive','4':'clerical','5':'seal','6':'ming','7':'fangsong','8':'gothic'}).map(([k,st]) =>
    `<button type="button" class="sbtn ${d===st?'on':''}" data-act="${st}"><kbd>${k}</kbd>${ZH[st]}</button>`
  ).join('');
  const savedBadge = d ? `<span class="tag ${d==='exclude'?'excl':'saved'}">已標：${ZH[d]||d}</span>` : '';
  wrap.innerHTML = `
  <div class="stage">
    <div class="img-col">
      <div class="crop-frame"><img src="/${it.image}" alt="${it.id}"></div>
      <div class="crop-meta">
        <div><span class="split-badge">${it.split}</span>${it.han || '—'}</div>
        <div>${it.group_id}</div>
        <div>${it.id}</div>
      </div>
    </div>
    <div class="info-col">
      <div class="compare">
        <span class="tag cur">目前標註：${ZH[it.current]||it.current} (${(it.p_current*100).toFixed(0)}%)</span>
        <span class="tag pred">v0.6 建議：${ZH[it.pred]||it.pred} (${(it.p_pred*100).toFixed(0)}%)</span>
        ${savedBadge}
      </div>
      <div class="bars">${bars}</div>
      <div class="quick-acts">
        <button type="button" class="qbtn pri" data-act="${it.pred}"><kbd>Enter</kbd>採納建議（${ZH[it.pred]||it.pred}）</button>
        <button type="button" class="qbtn ok" data-act="${it.current}"><kbd>c</kbd>維持原標（${ZH[it.current]||it.current}）</button>
        <button type="button" class="qbtn bad" data-act="exclude"><kbd>x</kbd>剔除壞圖/多字</button>
        <button type="button" class="qbtn" data-act="skip"><kbd>0</kbd>略過</button>
      </div>
      <div class="styles">${styleBtns}</div>
      <div class="nav-row">
        <span>第 ${idx + 1} / ${list.length} 筆（依模型反對程度排序）</span>
        <span>
          <button type="button" class="btn" id="prev-btn" ${idx===0?'disabled':''}>← 上一筆</button>
          <button type="button" class="btn" id="next-btn" ${idx>=list.length-1?'disabled':''}>下一筆 →</button>
        </span>
      </div>
    </div>
  </div>`;
}

async function decide(it, label, recordUndo=true){
  const prev = decisions.get(it.id) || '';
  if (recordUndo) undoStack.push({it, prev});
  if (label) decisions.set(it.id, label);
  else decisions.delete(it.id);
  document.querySelector('#save-pill').className = 'pill saving';
  document.querySelector('#save-txt').textContent = '儲存中…';
  await fetch('/api/decision', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({id:it.id, label, current:it.current, pred:it.pred}),
  });
  render();
}

document.addEventListener('click', async e => {
  const tab = e.target.closest('#filter-tabs button');
  if (tab){ filter = tab.dataset.f; idx = 0; render(); return; }
  const act = e.target.closest('[data-act]');
  if (act){
    const list = filtered();
    if (list[idx]) await decide(list[idx], act.dataset.act);
    return;
  }
  if (e.target.id === 'prev-btn'){ idx = Math.max(0, idx - 1); render(); }
  if (e.target.id === 'next-btn'){ idx = Math.min(filtered().length - 1, idx + 1); render(); }
  if (e.target.id === 'undo-btn' && undoStack.length){
    const last = undoStack.pop();
    await decide(last.it, last.prev, false);
  }
});

document.addEventListener('keydown', async e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches('input,textarea')) return;
  const list = filtered();
  const cur = list[idx];
  const k = e.key.toLowerCase();
  if (k === 'u' && undoStack.length){ e.preventDefault(); const last = undoStack.pop(); await decide(last.it, last.prev, false); return; }
  if (!cur) return;
  if (e.key === 'ArrowRight' || k === 'j'){ e.preventDefault(); idx = Math.min(list.length - 1, idx + 1); render(); }
  else if (e.key === 'ArrowLeft' || k === 'k'){ e.preventDefault(); idx = Math.max(0, idx - 1); render(); }
  else if (e.key === 'Enter' || e.key === ' '){ e.preventDefault(); await decide(cur, cur.pred); }
  else if (k === 'c'){ e.preventDefault(); await decide(cur, cur.current); }
  else if (Object.prototype.hasOwnProperty.call(KEYS, k)){ e.preventDefault(); await decide(cur, KEYS[k]); }
});

async function init(){
  const res = await fetch('/api/state');
  const data = await res.json();
  allItems = data.items || [];
  for (const [k,v] of Object.entries(data.decisions || {})) if (v) decisions.set(k, v);
  document.querySelector('#sub-txt').textContent = `共 ${allItems.length} 筆高分歧／低信心字樣`;
  render();
}
init();
</script>
</html>
"""


def serve_reeval(bench_dir: Path, work_dir: Path, *, host: str = "0.0.0.0", port: int = 8794) -> None:
    bench_dir = bench_dir.resolve()
    work_dir = work_dir.resolve()
    suspects_path = work_dir / "suspects.jsonl"
    if not suspects_path.is_file():
        raise FileNotFoundError(f"Missing {suspects_path}")
    items = [json.loads(line) for line in suspects_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    store = ReevalStore(work_dir)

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
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                self._send_json({"items": items, "decisions": store.snapshot()})
                return
            if path.startswith("/images/"):
                rel = path.lstrip("/")
                target = (bench_dir / rel).resolve()
                if not str(target).startswith(str((bench_dir / "images").resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                body = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/decision":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"ok": False, "error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                return
            result = store.record(
                str(payload.get("id") or ""),
                str(payload.get("label") or ""),
                current=str(payload.get("current") or ""),
                pred=str(payload.get("pred") or ""),
            )
            self._send_json(result, HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving re-eval bench on http://127.0.0.1:{port}/ ({len(items)} items, auto-saving to {work_dir.name}/overrides.json)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8794)
    args = parser.parse_args()
    serve_reeval(args.bench_dir, args.work_dir, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
