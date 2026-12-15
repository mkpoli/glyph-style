# Glyph Style Benchmark Results

All checkpoints below are evaluated with `benchmarks/score.py` under the rules in [PROTOCOL.md](PROTOCOL.md).

## Held-out Test & Zero-Shot Leaderboard

| Version | Backbone / Input | Open-Licence Test Acc | Open-Licence Macro-F1 | Far-Error Rate | Zero-Shot Calli-Tongji Acc (4,600) | Zero-Shot Calli-Tongji Macro-F1 | Weights |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.4` | ConvNeXt-Tiny (`160px`, raw gray) | — | — | — | 52.8% | 0.561 | internal |
| `v0.5` | ConvNeXt-Tiny (`192px`, binarise) | 84.6% | 0.812 | 1.24% | 53.6% | 0.574 | internal |
| **`v0.6.0`** | **ConvNeXt-Tiny (`224px`, binarise + thicken, T=0.8895)** | **87.1%** | **0.838** | **0.83%** | **62.2%** | **0.660** | [Release v0.6.0](https://github.com/mkpoli/glyph-style/releases/tag/v0.6.0) |

### `v0.6.0` Per-Class Breakdown (Combined Open-Licence Test, `n = 241`)

| Class | F1 |
| --- | ---: |
| `gothic` | 1.000 |
| `ming` | 0.993 |
| `seal` | 0.957 |
| `open-fonts` subset (overall) | 1.000 |

## `glyph-style-bench-v1` Held-Out Book Benchmark (`n = 558` test crops, book-disjoint)

| Version | Test Acc | Macro-F1 | Far-Error Rate | `regular` F1 | `cursive` F1 | `running` F1 | `ming` F1 | `gothic` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.6.0` (pre-v1 train) | 73.1% | 0.603 | 1.61% | 0.859 | 0.667 | 0.288 | 0.204 | 1.000 |

## Reproducing `v0.6.0` Evaluation

```sh
uv run python benchmarks/score.py \
  --manifest benchmarks/glyph-style-bench-v1/manifest.jsonl \
  --predictions artifacts/v0.6/test-preds.jsonl \
  --split test
```
