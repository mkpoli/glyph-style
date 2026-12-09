# Benchmark & Annotation Specification

## Open-weights licence policy

Released `glyph-style` model weights must be openly redistributable:

- **Training data for released weights**: Only open corpora and fonts whose licences permit redistribution of derived weights (e.g. CC BY-SA 4.0, CC0, MIT, SIL OFL 1.1, public domain). Examples include Glyph Atlas crops (HNG, CODH, CODH Tensho, public-domain woodblock editions) and open-source CJK fonts.
- **Non-commercial external datasets (e.g. Calli-Tongji, CC BY-NC 4.0)**: May be used strictly as **external evaluation benchmarks** to compare against published baselines, never as training data for released checkpoints.

## Manifest format (`manifest.jsonl`)

Each benchmark or training split is stored as UTF-8 JSON Lines, one record per character crop:

```json
{
  "id": "hng:12345",
  "image": "crops/hng/12345.png",
  "style": "regular",
  "character": "漢",
  "document_id": "hng:kaicheng",
  "group_id": "hng:kaicheng",
  "corpus": "hng",
  "production": "inscribed/stone",
  "licence": "CC BY-SA 4.0",
  "label_source": "document-confirmed",
  "split": "test",
  "notes": ""
}
```

### Required fields

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Unique sample identifier within the manifest |
| `image` | string | Path to the crop image, relative to the manifest directory |
| `style` | string | Canonical coarse or fine label from `taxonomy/styles.yaml` |
| `group_id` | string | Grouping key for leak-free splits (document ID, calligrapher name, or font family) |

### Recommended fields

- `character`: Unicode character or IDS string (if known).
- `document_id`: Source document or book identifier.
- `corpus`: Source dataset name (e.g. `hng`, `codh-full`, `codh-tensho`, `open-fonts`).
- `production`: Optional production method from `glyph-atlas` `production.yaml`.
- `licence`: Licence string for the source crop.
- `label_source`: Provenance of the label (`human-crop`, `document-confirmed`, `unit-verified`, `synthetic-font`).
- `split`: One of `train`, `val`, `test` (optional for unsplit pools).

## Split discipline (no hand or document leakage)

Never split crops randomly by image. Every crop sharing a `group_id` (same calligrapher, same manuscript/edition, or same font family) must belong to a single split (`train`, `val`, or `test`). Splitting by image measures writer/edition memorisation rather than style generalisation.

## Evaluation metrics

Every benchmark run reports:

1. **Coarse metrics** (all fine labels collapsed to their 7 coarse parents): accuracy, macro F1, per-class precision/recall/F1, and confusion matrix.
2. **Fine metrics** (when fine labels are present in both truth and predictions): accuracy, macro F1, and per-subtype recall.
3. **Per-group breakdown**: accuracy and predicted distribution per `group_id` (document, calligrapher, or font family) to expose domain shift and outlier hands.
