# Benchmark & Annotation Specification

## Open-weights licence policy

- **Code**: MIT.
- **Released weights**: Trained exclusively on open-licence sources (CC BY-SA 4.0, CC0, MIT, SIL OFL 1.1, public domain). Because share-alike status for weights trained on CC BY-SA corpora is unsettled, released weights trained on CC BY-SA data are published under **CC BY-SA 4.0** in **ONNX** format with a JSON model card (`classes`, `taxonomy_version`, `backbone`, `size`, `prepare_mode`, `mean`, `std`, `manifest_sha256`, `licence`).
- **Pretrained backbones**: Default training starts from `convnext_tiny.fb_in22k_ft_in1k` (Apache-2.0 weights pretrained on ImageNet). Use `--no-pretrained` when strict from-scratch provenance is required.
- **Non-commercial external datasets (e.g. Calli-Tongji, CC BY-NC 4.0)**: Supported strictly as read-only external evaluation benchmarks via `training/train_baseline.py --eval-calli-tongji`, never in training data for released checkpoints.

## Manifest format (`manifest.jsonl`)

Each benchmark or training split is stored as UTF-8 JSON Lines, one record per character crop:

```json
{
  "id": "codh-tensho:TE00003:00001",
  "image": "crops/codh-tensho/a1b2c3d4e5f60708.png",
  "style": "seal",
  "group_id": "codh-tensho:TE00003",
  "character": "𽀀",
  "han": "一",
  "document_id": "codh-tensho:TE00003",
  "corpus": "codh-tensho",
  "rendition": "scan",
  "source_url": "https://kokusho.nijl.ac.jp/api/iiif/...",
  "region_box": {"x": 1872, "y": 1003, "w": 155, "h": 16},
  "sha256": "...",
  "attribution": "CODH 篆書データセット (国文研・CODH)",
  "licence": "CC BY-SA 4.0",
  "label_source": "unit-verified",
  "split": "test"
}
```

### Required fields

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Unique sample identifier within the manifest |
| `image` | string | Path to the crop image, relative to the manifest directory |
| `style` | string | Canonical coarse or fine label from `src/glyph_style/data/styles.yaml` |
| `group_id` | string | Grouping key for leak-free splits (document ID, monument, calligrapher, or font family) |

### Provenance and paleographic metadata

- `character`: Source character or codepoint (may be in Unicode 18 Small Seal block `U+3D000–U+3FC3F`).
- `han`: Modern Han equivalent so the same character can be compared across styles.
- `source_url`, `region_box`, `sha256`, `attribution`, `licence`: Reproducibility and attribution fields.
- `style_alt`: Optional adjacent secondary style for genuinely transitional crops (e.g. `行楷` = `running` + `regular`, `行草` = `running` + `cursive`, transitional woodblock = `ming` + `regular`). Must be adjacent to `style` in `styles.yaml`.
- `source_style`: Work-level style label from an upstream collection (e.g. document confirmation, Calli-Tongji, 以觀書法), kept distinct from crop-level truth.
- `production`, `period`, `region`, `rendition` (`photo`, `scan`, `rubbing`, `hand-traced`, `font`), `annotator`, `label_source` (`human-crop`, `document-confirmed`, `unit-verified`, `synthetic-font`, `unassessed`).

## Split discipline and anti-confounding rules

1. **Group-level splits only**: Every crop sharing a `group_id` must belong to a single split (`train`, `val`, or `test`).
2. **Multi-corpus test requirement**: Any frozen benchmark used to rank models must draw each tested style from at least two independent corpora/sources to avoid measuring corpus-artifact classification.
3. **Crop-verified test labels**: Document-inherited labels (`document-confirmed`) are acceptable for training pools; frozen test splits should be crop-verified (`human-crop`) using `glyph-style annotate` in blind mode.

## Evaluation metrics

`glyph-style eval` reports:

1. **Coarse metrics** (all fine labels collapsed to their coarse parents; missing predictions counted as errors, never dropped): accuracy, macro F1, per-class precision/recall/F1, and confusion matrix.
2. **Fine metrics** (evaluated only on samples with fine ground-truth labels, reporting `coarse_only_predictions` separately).
3. **Group-macro accuracy** (`group_macro_accuracy`) and **per-corpus accuracy** (`per_corpus`), plus full `per_group` breakdowns.
