# Benchmarks

## Included seed pool

| Benchmark | Classes covered | Samples | Groups | Licence | Status |
| --- | --- | --- | --- | --- | --- |
| `glyph-atlas-v0` | `seal`, `regular`, `running`, `cursive` | see `glyph-atlas-v0/stats.json` | document-grouped | CC BY-SA 4.0 (HNG, CODH, CODH Tensho) | Seed pool (not yet a frozen ranking benchmark) |

> **Known limitations of `glyph-atlas-v0`**: `seal`, `running`, and `cursive` currently come from a single corpus each (`codh-tensho` / `codh-full`), and non-seal labels are inherited from document-level confirmations (`document-confirmed`). Use `glyph-atlas-v0` as an annotation and pipeline seed rather than a final model-ranking benchmark until multi-corpus coverage and blind crop-level verification are complete.

### Extracting from a local `glyph-atlas` checkout

`extract_glyph_atlas.py` deterministically samples character crops from a local `glyph-atlas` workspace (`hng`, `codh-full`, `codh-tensho`) with strict licence allow-listing, full provenance (`source_url`, `region_box`, `sha256`, `attribution`, `han`), and `(style, corpus)` stratified document splits:

```sh
uv --directory ../glyph-atlas run python ../glyph-style/benchmarks/extract_glyph_atlas.py \
  --atlas-root ../glyph-atlas \
  --out ../glyph-style/benchmarks/glyph-atlas-v0
```

Crop PNGs are written under `benchmarks/<name>/crops/` (gitignored locally) while `manifest.jsonl` and `stats.json` record the deterministic sample, provenance, and split assignments.

## Planned benchmarks

- **`open-fonts-v0`**: Rendered crops from SIL OFL / CC0 CJK fonts covering `ming/old`, `ming/modern`, `fangsong`, `gothic/square`, `gothic/rounded`, `regular/typeface`, `clerical/modern`, and `seal/small`, split by font family.
- **`woodblock-ming-v0`**: Blind crop-verified historical crops from public-domain woodblock editions (Song *Guangyun*, Yuan *Yupian*, *Kangxi Zidian*, Edo prints) targeting the `regular/woodblock` vs. `ming/old` vs. `ming/modern` boundary.
- **`paleography-v0`**: Open-licence oracle bone (`oracle`) and bronze (`bronze`) crops once dataset licences (e.g. HUST-OBC, OBC306, EVOBC) are verified.
- **External (not redistributed)**: Calli-Tongji (CC BY-NC 4.0) evaluated read-only via `training/train_baseline.py --eval-calli-tongji <zip>` for historical comparability with the original 5-way baseline (`0.735` acc / `0.758` macro F1).
