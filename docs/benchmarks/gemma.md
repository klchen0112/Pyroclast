# Gemma 4

Measured with BetterBench `--quick` on an RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM, one run per model, one chat. [How it is measured](../BENCHMARKS.md)

## 26B-A4B, 4-bit

`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` with its own draft model. All experts fit on the card.

<!-- gemma-26b-qat: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 424.3 |
| JSON | 411.3 |
| File edit | 408.8 |
| Summary | 396.8 |
| Code | 394.4 |
| Reasoning | 384.6 |
| Prose | 310.8 |
| Chat | 307.6 |
| **Weighted average** | **384.1** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 5,847 |
| 8K tokens | 6,510 |
| 16K tokens | 6,166 |
| 32K tokens | 5,208 |

**Time to the first token:** 99 ms (weighted median).

<!-- end of gemma-26b-qat -->

## 31B, 4-bit

`gemma-4-31B-it-Q4_K_S.gguf` with its own draft model. A dense model: every word needs nearly the whole file, which is why it writes more slowly than the 26B.

<!-- gemma-31b: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| File edit | 239.6 |
| JSON | 202.5 |
| Math | 169.8 |
| Code | 162.3 |
| Reasoning | 142.0 |
| Summary | 140.6 |
| Chat | 102.5 |
| Prose | 89.7 |
| **Weighted average** | **158.9** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 1,108 |
| 8K tokens | 1,134 |
| 16K tokens | 1,098 |
| 32K tokens | 978 |

**Time to the first token:** 206 ms (weighted median).

<!-- end of gemma-31b -->
