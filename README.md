# glyph-style

Classify CJK script and typeface styles (書體) from single-character crops, with an open hierarchical taxonomy, leak-free benchmarks, and a self-contained annotation tool.

Originated from the prototype script-style teacher in [Glyph Atlas](https://github.com/mkpoli/glyph-atlas) (`models/style/`), separated here so the taxonomy, benchmarks, annotations, and open-weight models can be developed and shared independently.

## Taxonomy

Two-level hierarchy defined in [`taxonomy/styles.yaml`](taxonomy/styles.yaml) (see [`docs/taxonomy.md`](docs/taxonomy.md) for typographic notes):

| Coarse style | Chinese / Japanese | Fine subtypes |
| --- | --- | --- |
| `seal` | 篆書 | `seal/small`, `seal/large` |
| `clerical` | 隸書 / 隷書 | `clerical/han`, `clerical/modern` |
| `regular` | 楷書 | `regular/brush`, `regular/woodblock`, `regular/typeface` |
| `running` | 行書 | — |
| `cursive` | 草書 | — |
| `ming` | 宋體・明朝體 | `ming/old`, `ming/modern`, `ming/fangsong` |
| `gothic` | 黑體・ゴシック体 | `gothic/square`, `gothic/rounded` |

## Install

```sh
uv sync --group dev          # core CLI, benchmarks, annotation tool, tests
uv sync --extra cpu          # add ONNX Runtime for CPU inference
uv sync --extra gpu          # add ONNX Runtime for CUDA inference
uv sync --group train        # add PyTorch + timm for training
```

## CLI

```sh
# Print the taxonomy table
uv run glyph-style taxonomy

# Validate a benchmark or annotation manifest
uv run glyph-style validate benchmarks/glyph-atlas-v0/manifest.jsonl

# Generate a self-contained HTML annotation page (crop-level or document-level)
uv run glyph-style annotate benchmarks/glyph-atlas-v0/manifest.jsonl --out work/review.html

# Run inference on a directory or manifest (ONNX or PyTorch checkpoint)
uv run glyph-style predict path/to/crops/ --model artifacts/best.onnx --out predictions.jsonl

# Evaluate predictions against a ground-truth manifest (coarse, fine, and per-group)
uv run glyph-style eval benchmarks/glyph-atlas-v0/manifest.jsonl predictions.jsonl --out report.json
```

## Open-weights policy

Released weights are trained exclusively on open-licence sources (CC BY-SA, CC0, MIT, SIL OFL, public domain). Non-commercial datasets such as Calli-Tongji (CC BY-NC 4.0) are supported only as external evaluation benchmarks, never as training data for released checkpoints. See [`docs/benchmark-spec.md`](docs/benchmark-spec.md) and [`benchmarks/README.md`](benchmarks/README.md).
