# Muse Glimmer 1.5 30B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, both with the DFlash2 draft model.

## 4-bit (Unbound Q4_K_M)

<a href="../img/muse-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-dark.svg">
  <img src="../img/muse-light.svg" width="880" alt="Muse Glimmer 1.5 30B, 4-bit, Pyroclast against Avalon: 177.0 tokens per second writing, 2.10 times as fast; reading 1.45x to 1.67x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- muse: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 249.0 | 103.3 | 2.41x |
| File edit | 216.0 | 92.5 | 2.34x |
| JSON | 194.8 | 93.2 | 2.09x |
| Math | 194.7 | 84.6 | 2.30x |
| Reasoning | 166.7 | 80.1 | 2.08x |
| Chat | 164.7 | 76.0 | 2.17x |
| Code | 160.6 | 78.8 | 2.04x |
| Prose | 131.4 | 72.5 | 1.81x |
| **Weighted average** | **177.0** | **84.1** | **2.10x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,662 | 996 | 1.67x |
| 8K tokens | 1,682 | 1,142 | 1.47x |
| 16K tokens | 1,663 | 1,122 | 1.48x |
| 32K tokens | 1,593 | 1,100 | 1.45x |

**Time to the first token:** 134 ms against 349 ms (weighted median).

<!-- end of muse -->

## 3-bit (GSQ-RCO IQ3_XXS)

<a href="../img/muse-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-3bit-dark.svg">
  <img src="../img/muse-3bit-light.svg" width="880" alt="Muse Glimmer 1.5 30B, 3-bit, Pyroclast against Avalon: 241.2 tokens per second writing, 2.25 times as fast; reading 1.39x to 1.60x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

This file is meant for [cards with 16 GB](../MODELS.md#the-3-bit-file). It writes faster than the 4-bit one and reads a little slower, because its weights take more work to unpack.

<!-- muse-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 332.3 | 124.4 | 2.67x |
| File edit | 279.9 | 109.9 | 2.55x |
| Math | 267.0 | 110.5 | 2.42x |
| JSON | 265.8 | 122.7 | 2.17x |
| Chat | 224.0 | 116.0 | 1.93x |
| Code | 223.8 | 110.1 | 2.03x |
| Reasoning | 218.0 | 98.3 | 2.22x |
| Prose | 196.1 | 86.0 | 2.28x |
| **Weighted average** | **241.2** | **107.4** | **2.25x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,576 | 988 | 1.60x |
| 8K tokens | 1,569 | 1,123 | 1.40x |
| 16K tokens | 1,554 | 1,106 | 1.41x |
| 32K tokens | 1,494 | 1,078 | 1.39x |

**Time to the first token:** 137 ms against 365 ms (weighted median).

<!-- end of muse-3bit -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [3-bit](../bench-results/2026-12-25-muse-3bit-avalon/README.md) · [Pyroclast 0.6.3](../bench-results/v0.6.3/README.md) · [0.6.25](../bench-results/v0.6.25/README.md) · [0.5.11](../bench-results/v0.5.11/README.md), all also with the INT4 and the 3-bit file · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
