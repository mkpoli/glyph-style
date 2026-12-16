# glyph-style

![Glyph Style Bench](docs/assets/social-preview.png)

Classify CJK script and typeface styles (書體) from single-character crops, with an open hierarchical taxonomy, book-disjoint historical benchmarks, auto-saving review tools, and open ONNX weights.

- **Benchmark (`glyph-style-bench-v2`):** [13,365 open-licence Kanji crops across 570 book/font-disjoint groups](https://github.com/mkpoli/glyph-style/releases/tag/bench-v2) ([protocol](benchmarks/PROTOCOL.md) · [results](benchmarks/RESULTS.md))
- **Open weights (`v0.6.0`):** [Calibrated ConvNeXt-Tiny ONNX + model card](https://github.com/mkpoli/glyph-style/releases/tag/v0.6.0) (79.0% acc / 0.773 macro-F1 / 1.30% far-error on `bench-v2` test)
- **Live deployment:** Powers style filtering across 3.25M+ historical crops on [Glyph Atlas](https://glyphatlas.org) (`mkpoli/glyph-atlas`)

## Taxonomy

Two-level hierarchy packaged in [`src/glyph_style/data/styles.yaml`](src/glyph_style/data/styles.yaml) (see [`docs/taxonomy.md`](docs/taxonomy.md) for typographic and paleographic notes):

| Coarse style | Chinese / Japanese | Fine subtypes | `glyph-atlas` mapping |
| --- | --- | --- | --- |
| `oracle` | 甲骨文 | — | — |
| `bronze` | 金文 | — | — |
| `seal` | 篆書 | `seal/large`, `seal/small` | `seal` |
| `clerical` | 隸書 / 隷書 | `clerical/early`, `clerical/han`, `clerical/modern` | `clerical` |
| `regular` | 楷書 | `regular/brush`, `regular/woodblock`, `regular/typeface` | `regular` |
| `running` | 行書 | — | `running` |
| `cursive` | 草書 | — | `cursive` |
| `fangsong` | 仿宋體・宋朝体 | — | `ming` |
| `ming` | 宋體・明朝體 | `ming/old`, `ming/modern` | `ming` |
| `gothic` | 黑體・ゴシック体 | `gothic/square`, `gothic/rounded` | `gothic` |

Auxiliary triage labels (`mixed`, `unassessed`, `illegible`, `non_han`) are available during annotation and excluded from core training classes.

## Install

```sh
uv sync --group dev          # core CLI, benchmarks, annotation tool, tests
uv sync --extra cpu          # add ONNX Runtime for CPU inference
uv sync --extra gpu          # add ONNX Runtime for CUDA inference
uv sync --group train        # add PyTorch + timm for training
```

## CLI

```sh
# Print the taxonomy table (or --json)
uv run glyph-style taxonomy

# Validate a benchmark or annotation manifest
uv run glyph-style validate benchmarks/glyph-atlas-v0/manifest.jsonl

# Generate a self-contained HTML crop-level annotation page (blind & stratified by default)
uv run glyph-style annotate benchmarks/glyph-atlas-v0/manifest.jsonl --limit 80 --out work/review.html

# Run inference on a directory or manifest (ONNX + JSON model card, or PyTorch checkpoint)
uv run glyph-style predict path/to/crops/ --model artifacts/best.onnx --out predictions.jsonl

# Evaluate predictions against a ground-truth manifest (coarse, fine, per-corpus, and per-group)
uv run glyph-style eval benchmarks/glyph-atlas-v0/manifest.jsonl predictions.jsonl --out report.json
```

## Open-weights policy

Code is MIT-licensed; released weights trained on CC BY-SA corpora are released under CC BY-SA 4.0 in ONNX format alongside a JSON model card (classes, taxonomy version, normalisation, manifest hash, licence). Non-commercial datasets such as Calli-Tongji (CC BY-NC 4.0) are supported strictly as external evaluation benchmarks via `training/train_baseline.py --eval-calli-tongji`. See [`docs/benchmark-spec.md`](docs/benchmark-spec.md).
