# Pyroclast 0.7.0

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2. BetterBench was run for the two new models only.

## Gemma 4

BetterBench `--quick`, one run each, one chat. All values: [Gemma 4](../../benchmarks/gemma.md).

| | Writes, weighted average | Reads 2K / 8K / 16K / 32K tokens | First token |
| --- | ---: | ---: | ---: |
| 26B-A4B, QAT, UD-Q4_K_XL | 384 tok/s | 5,847 / 6,510 / 6,166 / 5,208 tok/s | 99 ms |
| 31B, Q4_K_S | 159 tok/s | 1,108 / 1,134 / 1,098 / 978 tok/s | 206 ms |

The build that was measured differs from the published one in one point: Gemma's draft model now learns from guesses that were not used, too. Without that it hardly guessed any more after a chat with strong repetition penalties, until the
next start. The words it writes stay the same.

## Checked

- **26B-A4B against a 32-bit calculation** of the same file: mean KL divergence 0.023. Two such calculations that only differ in their rounding are 0.0215 apart.
- **31B against a 32-bit calculation**, 900 positions of three texts: 0.0005 when writing and 0.014 when reading, the most likely next token is the same 99.8% and 99.2% of the time. Nearly all of the 0.014 comes from a few spots in one text where the model stands between two answers.
- **Several agents** (26B-A4B with 2 and 4, 31B with 2, and with 4 in `--kv int8`): each gets what it gets alone, `same --slots`.
