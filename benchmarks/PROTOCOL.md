# Glyph Style Benchmark Protocol (`glyph-style-bench-v1`)

## 1. Task Definition

Given a single cropped CJK glyph image, predict its coarse script / typeface style from the 7-class taxonomy:

| ID | Label | CJK | Scope |
| --- | --- | --- | --- |
| 0 | `regular` | 楷書 | Handwritten, stele, and early/Song–Yuan woodblock regular script |
| 1 | `running` | 行書 | Semi-cursive running script (including running-regular) |
| 2 | `cursive` | 草書 | Cursive script (including Edo kuzushiji Hanzi) |
| 3 | `clerical` | 隸書 | Han–Qing clerical script and modern clerical typefaces |
| 4 | `seal` | 篆書 | Small seal script (小篆) and seal typefaces |
| 5 | `ming` | 宋體 / 明朝體 | Ming–Qing craft woodblock Song/Ming and modern Song/Ming serif typefaces |
| 6 | `gothic` | 黑體 / ゴシック | Modern sans-serif East Asian typefaces |

Optional fine-grained tag `fangsong` (仿宋) is tracked as a separate training/analysis class in `v0.6+` and maps to `ming` when scoring against the 7-class coarse protocol.

## 2. Grouping & Anti-Leakage Split Rules

- **Strict group-disjoint splits (`train` / `val` / `test`):** Every crop belongs to a `group_id` (`document_id` for historical books/editions, `font_family` for rendered typefaces). All crops from a `group_id` are assigned to the same split so no model can memorize book paper, scan grain, or font metrics across splits.
- **Han-only filtering:** Mixed Han+Kana Japanese editions are sampled exclusively on CJK Unified Ideographs (`U+3400–U+4DBF`, `U+4E00–U+9FFF`, `U+F900–U+FAFF`, `U+20000–U+3FFFF`), excluding Kana.
- **Bad-scan hygiene:** Crops smaller than `20px`, washed-out (`std < 22`), extreme ink ratio (`< 4%` or `> 58%`), or heavy bleed-through speckle are filtered out before benchmark sampling.
- **Open licences only:** Redistributed benchmark crops include only public-domain, CC0, CC BY / CC BY-SA, or SIL OFL sources. External non-commercial datasets (e.g. Calli-Tongji, CC BY-NC 4.0) are evaluated read-only as zero-shot out-of-domain checks and are never redistributed.

## 3. Metrics

Every submission is scored with `benchmarks/score.py`:

1. **Top-1 Accuracy** across all test crops.
2. **Macro-F1** across all classes present in the test split (primary ranking metric).
3. **Far-Error Rate:** Fraction of predictions whose error crosses non-adjacent style families (e.g. `seal` ↔ `cursive`, `gothic` ↔ `running`). Adjacent continuum pairs (`regular` ↔ `running`, `running` ↔ `cursive`, `regular` ↔ `ming`, `ming` ↔ `gothic`, `regular` ↔ `clerical`) are tracked separately as near-boundary confusions.
4. **Per-Class F1 & Confusion Matrix** for transparent failure analysis.

## 4. Prediction Format & Scoring

Write one JSON object per test crop (`predictions.jsonl`):

```json
{"id": "sample_0001", "pred": "regular", "confidence": 0.94}
```

Score against a benchmark manifest:

```sh
uv run python benchmarks/score.py \
  --manifest benchmarks/glyph-style-bench-v1/manifest.jsonl \
  --predictions predictions.jsonl \
  --split test
```
