"""Lightweight local HTTP server that auto-saves every quiz annotation directly to JSONL."""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .active import select_active_queue
from .annotate import render_annotation_page, select_stratified
from .schema import Sample, read_manifest, read_predictions


class AnnotationStore:
    """Thread-safe JSONL store backed by atomic writes."""

    def __init__(self, out_path: Path) -> None:
        self.out_path = out_path
        self._lock = threading.Lock()
        self._records: dict[str, dict] = {}
        if out_path.is_file():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._records[str(rec["id"])] = rec

    def answers(self) -> dict[str, str]:
        with self._lock:
            return {k: str(v["style"]) for k, v in self._records.items() if v.get("style")}

    def upsert(self, record: dict) -> int:
        with self._lock:
            self._records[str(record["id"])] = record
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                for rec in self._records.values():
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, self.out_path)
            return len(self._records)

    def stats(self) -> dict:
        with self._lock:
            return {
                "annotated": len(self._records),
                "by_style": dict(sorted(Counter(r.get("style", "") for r in self._records.values()).items())),
            }


def create_server(
    manifest_path: Path,
    out_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8795,
    limit: int = 0,
    seed: int = 0,
    blind: bool = True,
    annotator: str = "",
    atlas_url: str = "",
    title: str = "書體辨識",
    predictions_path: Path | None = None,
    max_per_group: int = 0,
    max_per_corpus: int = 0,
    max_confidence: float | None = 0.85,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the quiz UI with live auto-save."""
    store = AnnotationStore(out_path)
    raw_samples = read_manifest(manifest_path)
    if predictions_path is not None:
        preds = read_predictions(predictions_path)
        scored = select_active_queue(
            raw_samples,
            preds,
            already_annotated=set(store.answers()),
            max_per_group=max_per_group or 3,
            max_per_corpus=max_per_corpus,
            max_confidence=max_confidence,
            limit=limit,
        )
        all_samples: list[Sample] = [item.sample for item in scored]
    else:
        all_samples = select_stratified(raw_samples, limit=limit, seed=seed)
    base_dir = manifest_path.parent

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html", "/annotate.html"):
                html_doc = render_annotation_page(
                    all_samples,
                    base_dir,
                    title=title,
                    embed_images=True,
                    blind=blind,
                    annotator=annotator,
                    atlas_url=atlas_url,
                    auto_save=True,
                    initial_answers=store.answers(),
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_doc)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_doc)
                return
            if self.path == "/api/stats":
                self._send_json({"total": len(all_samples), **store.stats()})
                return
            self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/answer":
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                record = dict(payload["record"])
                record["id"] = str(payload["id"])
                record["style"] = str(payload["style"])
                if payload.get("style_alt"):
                    record["style_alt"] = str(payload["style_alt"])
                else:
                    record.pop("style_alt", None)
                record["label_source"] = "human-crop"
                if payload.get("annotator"):
                    record["annotator"] = str(payload["annotator"])
            except (KeyError, ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            count = store.upsert(record)
            self._send_json({"ok": True, "saved": count})

    return ThreadingHTTPServer((host, port), Handler)
