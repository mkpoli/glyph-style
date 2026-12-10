"""Command-line interface for glyph-style."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from PIL import Image

from .active import select_active_queue
from .annotate import render_annotation_page, select_stratified
from .atlas_sync import build_atlas_batches, post_atlas_batches
from .metrics import evaluate
from .model import StyleClassifier
from .schema import read_manifest, read_predictions, validate_manifest, write_predictions
from .server import create_server
from .taxonomy import default_taxonomy

app = typer.Typer(help="Classify CJK script and typeface styles (書體) from single-character crops.")

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


@app.command()
def taxonomy(
    as_json: Annotated[bool, typer.Option("--json", help="Emit taxonomy as JSON.")] = False,
) -> None:
    """Print the hierarchical style taxonomy."""
    tax = default_taxonomy()
    if as_json:
        payload = {
            "version": tax.version,
            "coarse": [
                {
                    "id": c.id,
                    "en": c.en,
                    "zh": c.zh,
                    "ja": c.ja,
                    "subtypes": [s.id for s in tax.subtypes_of(c.id)],
                    "glyph_atlas": tax.to_glyph_atlas(c.id),
                }
                for c in tax.coarse
            ],
            "auxiliary": [a.id for a in tax.auxiliary],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    for entry in tax.coarse:
        subs = ", ".join(s.id for s in tax.subtypes_of(entry.id)) or "-"
        typer.echo(f"{entry.id:10s}  {entry.zh or entry.en:12s}  subtypes: {subs}")


@app.command()
def validate(
    manifest: Annotated[Path, typer.Argument(help="Path to manifest.jsonl.")],
    check_images: Annotated[bool, typer.Option("--check-images", help="Verify image files exist.")] = False,
    allow_auxiliary: Annotated[
        bool, typer.Option("--allow-auxiliary", help="Allow auxiliary triage labels.")
    ] = False,
) -> None:
    """Validate a benchmark or annotation manifest JSONL."""
    errors = validate_manifest(
        manifest,
        check_images=check_images,
        allow_auxiliary=allow_auxiliary,
    )
    if errors:
        for err in errors:
            typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1)
    samples = read_manifest(manifest)
    typer.echo(f"OK: {len(samples)} samples valid ({manifest})")


@app.command()
def annotate(
    manifest: Annotated[Path, typer.Argument(help="Path to manifest.jsonl.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output HTML path.")] = Path("work/review.html"),
    limit: Annotated[int, typer.Option("--limit", help="Maximum crops to include (0 = all).")] = 200,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle seed for sampling.")] = 0,
    show_initial: Annotated[
        bool, typer.Option("--show-initial", help="Show initial labels as dashed hints (default blind).")
    ] = False,
    annotator: Annotated[str, typer.Option("--annotator", help="Default annotator handle.")] = "",
    atlas_url: Annotated[
        str, typer.Option("--atlas-url", help="Optional Glyph Atlas base URL for direct /atlas/styles sync.")
    ] = "",
    title: Annotated[str, typer.Option("--title", help="HTML page title.")] = "書體辨識",
    predictions: Annotated[
        Path | None,
        typer.Option("--predictions", help="Optional predictions JSONL to surface only uncertain crops."),
    ] = None,
    max_per_group: Annotated[
        int, typer.Option("--max-per-group", help="Cap crops per document/book when using --predictions.")
    ] = 3,
    max_per_corpus: Annotated[
        int, typer.Option("--max-per-corpus", help="Cap crops per corpus/edition (0 = unlimited).")
    ] = 0,
    max_confidence: Annotated[
        float, typer.Option("--max-confidence", help="Drop agreeing crops above this confidence (0-1).")
    ] = 0.85,
    no_embed: Annotated[
        bool, typer.Option("--no-embed", help="Link images instead of embedding PNGs.")
    ] = False,
) -> None:
    """Generate a self-contained HTML crop-level quiz annotation page from a manifest."""
    raw = read_manifest(manifest)
    if predictions is not None:
        samples = [
            item.sample
            for item in select_active_queue(
                raw,
                read_predictions(predictions),
                max_per_group=max_per_group,
                max_per_corpus=max_per_corpus,
                max_confidence=max_confidence,
                limit=limit,
            )
        ]
    else:
        samples = select_stratified(raw, limit=limit, seed=seed)
    html_text = render_annotation_page(
        samples,
        manifest.parent,
        title=title,
        embed_images=not no_embed,
        blind=not show_initial,
        annotator=annotator,
        atlas_url=atlas_url,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    typer.echo(f"Wrote {len(samples)} crops to {out}")


@app.command()
def predict(
    source: Annotated[Path, typer.Argument(help="Manifest JSONL, image file, or directory of images.")],
    model: Annotated[Path, typer.Option("--model", "-m", help="Path to .onnx or .pt checkpoint.")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write predictions JSONL here.")] = None,
    device: Annotated[str, typer.Option("--device", help="Device: auto, cpu, or cuda.")] = "auto",
    batch_size: Annotated[int, typer.Option("--batch-size", help="Batch size.")] = 64,
    mode: Annotated[
        str, typer.Option("--mode", help="Preparation mode: binarise or grayscale.")
    ] = "binarise",
) -> None:
    """Run style inference on a manifest, image, or directory."""
    clf = StyleClassifier(model, device=device, prepare_mode=mode)
    targets: list[tuple[str, str, Path]] = []
    if source.is_file() and source.suffix.lower() == ".jsonl":
        for sample in read_manifest(source):
            targets.append((sample.id, sample.image, (source.parent / sample.image).resolve()))
    elif source.is_file():
        targets.append((source.stem, source.name, source.resolve()))
    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                rel = path.relative_to(source).as_posix()
                targets.append((rel, rel, path))
    else:
        raise typer.BadParameter(f"source not found: {source}")

    predictions = []
    batch: list[tuple[str, str, Image.Image]] = []
    for sample_id, image_ref, path in targets:
        with Image.open(path) as img:
            batch.append((sample_id, image_ref, img.copy()))
        if len(batch) >= batch_size:
            predictions.extend(clf.predict_batch(batch))
            batch.clear()
    if batch:
        predictions.extend(clf.predict_batch(batch))

    if out is not None:
        write_predictions(out, predictions)
        typer.echo(f"Wrote {len(predictions)} predictions to {out}")
    else:
        for pred in predictions:
            typer.echo(json.dumps(pred.to_dict(), ensure_ascii=False))


@app.command("eval")
def eval_cmd(
    manifest: Annotated[Path, typer.Argument(help="Ground-truth manifest.jsonl.")],
    predictions: Annotated[Path, typer.Argument(help="Predictions JSONL.")],
    split: Annotated[
        str | None, typer.Option("--split", help="Evaluate only this split (train/val/test).")
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Optional JSON report output path.")] = None,
) -> None:
    """Evaluate predictions against a ground-truth manifest."""
    report = evaluate(
        read_manifest(manifest),
        read_predictions(predictions),
        split=split,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote evaluation report to {out}")
    typer.echo(rendered)


@app.command("sync-atlas")
def sync_atlas(
    annotations: Annotated[Path, typer.Argument(help="Confirmed annotations JSONL.")],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write `/atlas/styles` batch JSON here.")
    ] = None,
    api_url: Annotated[
        str, typer.Option("--api-url", help="POST batches directly to `<api-url>/atlas/styles`.")
    ] = "",
    cookie: Annotated[str, typer.Option("--cookie", help="Optional session Cookie header.")] = "",
    bearer: Annotated[str, typer.Option("--bearer", help="Optional Bearer token.")] = "",
) -> None:
    """Map confirmed annotations to Glyph Atlas `/atlas/styles` batches and optionally POST them."""
    plan = build_atlas_batches(read_manifest(annotations))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan.batches, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "mapped": plan.mapped_count,
        "skipped": plan.skipped_count,
        "skipped_styles": plan.skipped_styles,
        "batches": len(plan.batches),
    }
    if api_url:
        summary["sync"] = post_atlas_batches(plan.batches, api_url, cookie=cookie, bearer=bearer)
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command()
def serve(
    manifest: Annotated[Path, typer.Argument(help="Path to manifest.jsonl.")],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Auto-saved annotations JSONL path.")
    ] = Path("annotations.jsonl"),
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8795,
    limit: Annotated[int, typer.Option("--limit", help="Maximum crops to serve (0 = all).")] = 0,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle seed.")] = 0,
    show_initial: Annotated[
        bool, typer.Option("--show-initial", help="Show initial labels as dashed hints.")
    ] = False,
    annotator: Annotated[str, typer.Option("--annotator", help="Default annotator handle.")] = "",
    atlas_url: Annotated[
        str, typer.Option("--atlas-url", help="Optional Glyph Atlas URL for /atlas/styles sync.")
    ] = "https://glyphatlas.org",
    predictions: Annotated[
        Path | None,
        typer.Option("--predictions", help="Predictions JSONL to surface only low-confidence crops."),
    ] = None,
    max_per_group: Annotated[
        int, typer.Option("--max-per-group", help="Cap crops per book/document when using --predictions.")
    ] = 3,
    max_per_corpus: Annotated[
        int, typer.Option("--max-per-corpus", help="Cap crops per corpus/edition (0 = unlimited).")
    ] = 0,
    max_confidence: Annotated[
        float, typer.Option("--max-confidence", help="Drop agreeing crops above this confidence (0-1).")
    ] = 0.85,
) -> None:
    """Serve the quiz UI locally and auto-save every annotation directly to JSONL."""
    server = create_server(
        manifest,
        out,
        host=host,
        port=port,
        limit=limit,
        seed=seed,
        blind=not show_initial,
        annotator=annotator,
        atlas_url=atlas_url,
        predictions_path=predictions,
        max_per_group=max_per_group,
        max_per_corpus=max_per_corpus,
        max_confidence=max_confidence,
    )
    typer.echo(f"Serving glyph-style quiz on http://{host}:{port}/ -> auto-saving to {out}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
