# BetterBench of Pyroclast 0.6.3

Made on 2026-12-28 with `python tools/version_bench.py`, against [0.6.25](../v0.6.25/README.md) on the same day.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Expect a few percent of difference between runs.

| Tokens per second, 0.6.25 → 0.6.3 | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk 95B | 220.2 → 224.6 (+2%) | 4,299 → 4,485 (+4%) | 5,226 → 5,315 (+2%) | 5,398 → 5,495 (+2%) | 5,327 → 5,404 (+1%) | 165 → 163 ms |
| Qwen4 4-bit | 287.2 → 305.6 (+6%) | 5,542 → 6,138 (+11%) | 6,823 → 7,500 (+10%) | 7,138 → 7,779 (+9%) | 6,995 → 7,731 (+11%) | 125 → 105 ms |
| Qwen4 8-bit | 202.0 → 211.1 (+4%) | 4,718 → 4,910 (+4%) | 6,259 → 6,665 (+6%) | 6,798 → 7,345 (+8%) | 6,727 → 7,279 (+8%) | 177 → 176 ms |
| Qwen4 3-bit | 300.8 → 323.8 (+8%) | 5,505 → 6,085 (+11%) | 6,891 → 7,456 (+8%) | 7,241 → 7,883 (+9%) | 7,127 → 7,811 (+10%) | 125 → 112 ms |
| Qwen4 35B-A3B Unbound | 298.9 → 311.1 (+4%) | 5,452 → 6,055 (+11%) | 6,752 → 7,404 (+10%) | 7,142 → 7,802 (+9%) | 7,054 → 7,699 (+9%) | 128 → 114 ms |
| Muse Glimmer 4-bit | 173.0 → 177.0 (+2%) | 1,654 → 1,662 (0%) | 1,640 → 1,682 (+3%) | 1,625 → 1,663 (+2%) | 1,557 → 1,593 (+2%) | 139 → 134 ms |
| Muse Glimmer INT4 | 213.0 → 227.1 (+7%) | 1,611 → 1,681 (+4%) | 1,644 → 1,688 (+3%) | 1,627 → 1,667 (+2%) | 1,562 → 1,597 (+2%) | 138 → 129 ms |
| Muse Glimmer 3-bit | 232.5 → 241.2 (+4%) | 1,544 → 1,576 (+2%) | 1,535 → 1,569 (+2%) | 1,516 → 1,554 (+3%) | 1,457 → 1,494 (+2%) | 152 → 137 ms |

One run per version and file, but three for NemoChonk, whose writing speed differs most from run to run: 0.6.25 wrote 210.8, 220.2, 220.5 tokens per second and 0.6.3 219.0, 224.6, 225.9. The middle run
of each is in the table.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. Qwen3.8-Flash-Next and DeepSeek V4.1 Flash were not run: the file of Flash-Next the charts use was not on this PC any more, and the
code for DeepSeek on the graphics card is the same as in 0.6.25, instruction for instruction.

## What changed

- **Qwen4** guesses up to five words in a row instead of three. For prompts, the look-up of keys and values takes two waves a group instead of four, and groups of experts leave out every 16 words that are not there.
- **NemoChonk** guesses with the signs of the word table, chooses the experts together with the calculation that follows, and leaves out missing words in the same way. On cards with less than 24 GB, more of the draft
  head's experts stay on the card.
- **Muse Glimmer:** writing by [fritanga](https://github.com/fritanga) (#116). The matrices of a prompt fetch the next numbers while they multiply, and the draft model sees a prompt all at once
  (ideas by fritanga, #107).
- On RDNA 2 the experts' kernels are those of 0.6.25: leaving out missing words would need more registers than such a card has.

Nothing of this uses fewer bits or approximates more than before.
