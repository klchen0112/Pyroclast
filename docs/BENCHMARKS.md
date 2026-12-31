# Benchmarks

[← Start page](../README.md)

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/models-dark.svg">
  <img src="img/models-light.svg" width="880" alt="How fast Pyroclast is on an RX 7900 XTX. NemoChonk Nano 95B, Uncensored MXFP4: writes 225 tokens per second, reads 5,175. Qwen4 35B-A3B, UD-Q4_K_XL: writes 306 tokens per second, reads 7,287. Qwen4 35B-A3B, UD-Q8_K_XL: writes 211 tokens per second, reads 6,550. Qwen4 35B-A3B, UD-Q3_K_XL: writes 324 tokens per second, reads 7,309. Qwen3.8-Flash-Next, UD-Q4_K_XL: writes 90 tokens per second, reads 2,716. Muse Glimmer 1.5 30B, Unbound Q4_K_M: writes 177 tokens per second, reads 1,650. Muse Glimmer 1.5 30B, GSQ-RCO IQ3_XXS: writes 241 tokens per second, reads 1,548. Gemma 4 26B-A4B, QAT UD-Q4_K_XL: writes 384 tokens per second, reads 5,933. Gemma 4 31B, Q4_K_S: writes 159 tokens per second, reads 1,079. DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS: writes 48 tokens per second, reads 1,549.">
</picture>

<!-- summary: filled in by tools/readme_art.py -->

| Model | Against | Writes | Speedup | Reads up to | Speedup, 2K to 32K prompts | First token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [NemoChonk Nano 95B](benchmarks/nemochonk.md) | Valinor | 225 tok/s | 1.46x | 5,495 tok/s | 1.64x to 2.21x | 163 ms, instead of 250 |
| [Qwen4 35B-A3B, 4-bit](benchmarks/qwen4.md) | Avalon | 306 tok/s | 1.95x | 7,779 tok/s | 1.47x to 3.84x | 105 ms, instead of 171 |
| [Qwen4 35B-A3B, 8-bit](benchmarks/qwen4.md) | Avalon | 211 tok/s | 1.72x | 7,345 tok/s | 1.15x to 5.14x | 176 ms, instead of 468 |
| [Qwen4 35B-A3B, 3-bit](benchmarks/qwen4.md) | Avalon | 324 tok/s | 1.91x | 7,883 tok/s | 1.21x to 2.09x | 112 ms, instead of 154 |
| [Qwen3.8-Flash-Next, 4-bit](benchmarks/flash-next.md) | Avalon | 90 tok/s | 1.31x | 3,260 tok/s | 1.01x to 3.21x | 496 ms, instead of 1027 |
| [Muse Glimmer 1.5 30B, 4-bit](benchmarks/muse.md) | Avalon | 177 tok/s | 2.10x | 1,682 tok/s | 1.45x to 1.67x | 134 ms, instead of 349 |
| [Muse Glimmer 1.5 30B, 3-bit](benchmarks/muse.md) | Avalon | 241 tok/s | 2.25x | 1,576 tok/s | 1.39x to 1.60x | 137 ms, instead of 365 |
| [Gemma 4 26B-A4B, 4-bit](benchmarks/gemma.md) | not compared | 384 tok/s | | 6,510 tok/s | | 99 ms |
| [Gemma 4 31B, 4-bit](benchmarks/gemma.md) | not compared | 159 tok/s | | 1,134 tok/s | | 206 ms |
| [DeepSeek V4.1 Flash, 2-bit](benchmarks/deepseek.md) | Avalon cannot run it | 48 tok/s | | 2,176 tok/s | | 854 ms |

<!-- end of summary -->

**Every task and prompt length:** [NemoChonk](benchmarks/nemochonk.md) · [Qwen4](benchmarks/qwen4.md) · [Muse Glimmer](benchmarks/muse.md) · [Qwen3.8-Flash-Next](benchmarks/flash-next.md) · [DeepSeek V4.1 Flash](benchmarks/deepseek.md) · [Gemma 4](benchmarks/gemma.md)<br>
**On other PCs:** [measured by users](benchmarks/community.md), by model and graphics card<br>
**Quality:** [against Avalon and Strata](QUALITY.md)<br>
**Over time:** [from version to version](benchmarks/versions.md) · [older runs](benchmarks/older-runs.md)

## How the comparison was made

One engine after the other on the same PC with the same model file: Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: five passes for each of eight writing tasks at temperature 0.7, eight prompts for each of four lengths.
That is little, so small differences mean nothing. Where the other engine ran in several setups, the faster one counts.
DeepSeek V4.1 Flash ran with Pyroclast only, because Avalon does not support it.

The models ran against different engines on different days. Compare each model with its rival, not the models with each other.
