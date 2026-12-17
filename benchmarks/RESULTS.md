# Glyph Style Benchmark Results

All checkpoints below are evaluated with `benchmarks/score.py` under the rules in [PROTOCOL.md](PROTOCOL.md).

## Held-out Test & Zero-Shot Leaderboard

| Version | Backbone / Input | Open-Licence Test Acc | Open-Licence Macro-F1 | Far-Error Rate | Zero-Shot Calli-Tongji Acc (4,600) | Zero-Shot Calli-Tongji Macro-F1 | Weights |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.4` | ConvNeXt-Tiny (`160px`, raw gray) | — | — | — | 52.8% | 0.561 | internal |
| `v0.5` | ConvNeXt-Tiny (`192px`, binarise) | 84.6% | 0.812 | 1.24% | 53.6% | 0.574 | internal |
| `v0.6.0` | ConvNeXt-Tiny (`224px`, binarise + thicken, T=0.8895) | 87.1% | 0.838 | 0.83% | 62.2% | 0.660 | [Release v0.6.0](https://github.com/mkpoli/glyph-style/releases/tag/v0.6.0) |
| **`v0.7.0`** | **ConvNeXt-Tiny (`224px`, binarise + thicken, T=0.7062, `bench-v2` train)** | **90.3%** *(bench-v2)* | **0.832** *(bench-v2)* | **1.09%** | **68.3%** | **0.712** | `artifacts/v0.7/best.onnx` |

### `v0.6.0` Per-Class Breakdown (Combined Open-Licence Test, `n = 241`)

| Class | F1 |
| --- | ---: |
| `gothic` | 1.000 |
| `ming` | 0.993 |
| `seal` | 0.957 |
| `open-fonts` subset (overall) | 1.000 |

## `glyph-style-bench-v2` Held-Out Book Benchmark (`n = 1,921` test crops, 570 book/font-disjoint groups)

| Version | Test Acc | Macro-F1 | Far-Error Rate | `seal` F1 | `regular` F1 | `running` F1 | `cursive` F1 | `ming` F1 | `gothic` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.6.0` (pre-v2 train) | 79.0% | 0.773 | 1.30% | 0.968 | 0.854 | 0.392 | 0.806 | 0.620 | 1.000 |
| **`v0.7.0` (`bench-v2` train)** | **90.3%** | **0.832** | **1.09%** | **0.899** | **0.944** | **0.504** | **0.815** | **0.856** | **0.976** |

## `glyph-style-bench-v1` Held-Out Book Benchmark (`n = 558` raw / `553` crop-verified)

| Version | Test Acc | Macro-F1 | Far-Error Rate | `regular` F1 | `cursive` F1 | `running` F1 | `ming` F1 | `gothic` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.6.0` (`v1` raw) | 73.1% | 0.603 | 1.61% | 0.859 | 0.667 | 0.288 | 0.204 | 1.000 |
| `v0.6.0` (`v1.1` crop-verified) | 83.4% | 0.714 | 0.72% | 0.904 | 0.844 | 0.529 | 0.300 | 0.992 |

## Reproducing `v0.6.0` Evaluation

```sh
uv run python benchmarks/score.py \
  --manifest benchmarks/glyph-style-bench-v1/manifest.jsonl \
  --predictions artifacts/v0.6/test-preds.jsonl \
  --split test
```
