import json
import threading
import urllib.request
from pathlib import Path

from PIL import Image

from glyph_style.schema import Sample, read_manifest, write_manifest
from glyph_style.server import create_server


def test_serve_autosaves_answers_to_jsonl(tmp_path: Path):
    Image.new("L", (32, 32), color=240).save(tmp_path / "a.png")
    manifest = tmp_path / "manifest.jsonl"
    out = tmp_path / "human-annotations.jsonl"
    write_manifest(
        manifest,
        [Sample(id="s1", image="a.png", style="regular", group_id="g1", character="漢")],
    )

    server = create_server(manifest, out, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        html_body = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert '"autoSave": true' in html_body

        payload = json.dumps(
            {
                "id": "s1",
                "style": "running",
                "annotator": "tester",
                "record": {"id": "s1", "image": "a.png", "group_id": "g1", "character": "漢"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/answer",
            data=payload,
            headers={"content-type": "application/json"},
            method="POST",
        )
        resp = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert resp == {"ok": True, "saved": 1}

        saved = read_manifest(out)
        assert len(saved) == 1
        assert saved[0].id == "s1"
        assert saved[0].style == "running"
        assert saved[0].annotator == "tester"
        assert saved[0].label_source == "human-crop"

        stats = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats").read().decode("utf-8"))
        assert stats == {"total": 1, "annotated": 1, "by_style": {"running": 1}}
    finally:
        server.shutdown()
        server.server_close()
