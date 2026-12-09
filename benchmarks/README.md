# Benchmarks

## Included benchmarks

| Benchmark | Classes covered | Samples | Groups | Licence | Status |
| --- | --- | --- | --- | --- | --- |
| `glyph-atlas-v0` | `seal`, `regular`, `running`, `cursive` | see `glyph-atlas-v0/stats.json` | document-grouped | CC BY-SA 4.0 (HNG, CODH, CODH Tensho) | Initial seed |

### Extracting from a local `glyph-atlas` checkout

`extract_glyph_atlas.py` deterministically samples character crops from a local `glyph-atlas` workspace (`hng`, `codh-full`, `codh-tensho`) using human-confirmed document styles (`data/vocab/document-styles.yaml`) and unit-level `seal` labels:

```sh
uv --directory ../glyph-atlas run python ../glyph-style/benchmarks/extract_glyph_atlas.py \
  --atlas-root ../glyph-atlas \
  --out ../glyph-style/benchmarks/glyph-atlas-v0
```

Crop PNGs are written under `benchmarks/<name>/crops/` (gitignored) while `manifest.jsonl` and `stats.json` record the exact deterministic sample and split assignments.

## Planned benchmarks

- **`open-fonts-v0`**: Rendered crops from SIL OFL / CC0 CJK fonts covering `ming/old`, `ming/modern`, `ming/fangsong`, `gothic/square`, `gothic/rounded`, `regular/typeface`, `clerical/modern`, and `seal/small`, split by font family.
- **`woodblock-ming-v0`**: Human-annotated historical crops from public-domain woodblock editions (Song *Guangyun*, Yuan *Yupian*, *Kangxi Zidian*, Edo prints) targeting the `regular/woodblock` vs. `ming/old` vs. `ming/modern` boundary.
- **External (not redistributed)**: Calli-Tongji (CC BY-NC 4.0) evaluated via `--calli-tongji-zip` for historical comparability with the original 5-way baseline (`0.735` acc / `0.758` macro F1).
