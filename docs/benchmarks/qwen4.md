# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the three files.

## 4-bit (UD-Q4_K_XL)

<a href="../img/qwen4-4bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-4bit-dark.svg">
  <img src="../img/qwen4-4bit-light.svg" width="880" alt="Qwen4 35B-A3B, 4-bit, Pyroclast against Avalon: 305.6 tokens per second writing, 1.95 times as fast; reading 1.47x to 3.84x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-4bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| JSON | 369.0 | 173.8 | 2.12x |
| Math | 351.4 | 177.4 | 1.98x |
| File edit | 325.4 | 162.1 | 2.01x |
| Summary | 309.1 | 165.9 | 1.86x |
| Reasoning | 306.5 | 139.6 | 2.20x |
| Code | 302.4 | 164.7 | 1.84x |
| Chat | 259.5 | 133.4 | 1.95x |
| Prose | 231.5 | 137.5 | 1.68x |
| **Weighted average** | **305.6** | **156.8** | **1.95x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 6,138 | 1,598 | 3.84x |
| 8K tokens | 7,500 | 4,693 | 1.60x |
| 16K tokens | 7,779 | 4,388 | 1.77x |
| 32K tokens | 7,731 | 5,271 | 1.47x |

**Time to the first token:** 105 ms against 171 ms (weighted median).

<!-- end of qwen4-4bit -->

## 8-bit (UD-Q8_K_XL)

<a href="../img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-dark.svg">
  <img src="../img/qwen4-light.svg" width="880" alt="Qwen4 35B-A3B, 8-bit, Pyroclast against Avalon: 211.1 tokens per second writing, 1.72 times as fast; reading 1.15x to 5.14x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-8bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 242.0 | 136.6 | 1.77x |
| Summary | 232.8 | 119.9 | 1.94x |
| Code | 222.8 | 126.3 | 1.76x |
| File edit | 221.4 | 126.6 | 1.75x |
| JSON | 221.0 | 129.2 | 1.71x |
| Reasoning | 198.0 | 122.8 | 1.61x |
| Chat | 181.6 | 106.2 | 1.71x |
| Prose | 173.9 | 106.6 | 1.63x |
| **Weighted average** | **211.1** | **122.5** | **1.72x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,910 | 956 | 5.14x |
| 8K tokens | 6,665 | 3,174 | 2.10x |
| 16K tokens | 7,345 | 5,787 | 1.27x |
| 32K tokens | 7,279 | 6,354 | 1.15x |

**Time to the first token:** 176 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## 3-bit (UD-Q3_K_XL)

<a href="../img/qwen4-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-3bit-dark.svg">
  <img src="../img/qwen4-3bit-light.svg" width="880" alt="Qwen4 35B-A3B, 3-bit, Pyroclast against Avalon: 323.8 tokens per second writing, 1.91 times as fast; reading 1.21x to 2.09x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

On a 24 GB card this file is hardly faster than the 4-bit one. It is meant for [cards with 12 or 16 GB](../bench-results/2026-12-22-qwen4-3bit/README.md).

<!-- qwen4-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| JSON | 394.1 | 182.7 | 2.16x |
| Math | 363.6 | 188.4 | 1.93x |
| File edit | 343.2 | 172.5 | 1.99x |
| Code | 327.9 | 175.7 | 1.87x |
| Summary | 320.9 | 171.6 | 1.87x |
| Reasoning | 320.2 | 167.7 | 1.91x |
| Chat | 262.6 | 141.5 | 1.86x |
| Prose | 239.5 | 142.7 | 1.68x |
| **Weighted average** | **323.8** | **169.4** | **1.91x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 6,085 | 2,911 | 2.09x |
| 8K tokens | 7,456 | 5,741 | 1.30x |
| 16K tokens | 7,883 | 6,180 | 1.28x |
| 32K tokens | 7,811 | 6,450 | 1.21x |

**Time to the first token:** 112 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
Pyroclast 0.6.3 ran on 28 December. Avalon ran on the 22nd with the 3-bit file and on the 21st with the other two, possibly with a lower power limit of the graphics card.
How much of the lead is due to that is not known; Pyroclast's versions of those days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.6.3](../bench-results/v0.6.3/README.md) · [0.6.25](../bench-results/v0.6.25/README.md) · [0.5.5](../bench-results/v0.5.5/README.md) · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
