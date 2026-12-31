# Pyroclast 0.6.4

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2.

## BetterBench

Not run yet with this version. All numbers below are direct comparisons.

## The slowdown of 0.6.3

0.6.3 was built in 16 parts that were not joined at the end (`lto = "off"`), which made builds much shorter. Small functions of the 4-bit formats then stayed calls from one part to another, and with AVX2 an expert took up to five times
as long. It was missed because the check ran with AVX-512 only. [ppkrol](https://github.com/ppkrol) found it (#128, #130). With `lto = "thin"` the parts are still built side by side, and joined where it counts.

`bench --pp 2000 --tg 400`, on this PC with `--simd avx2 --threads 8`. Microseconds per expert with 1 and with 32 tokens (`PYROCLAST_PACE=1`):

| | 0.6.25 | 0.6.3 | 0.6.3 with `lto = "thin"` |
| --- | ---: | ---: | ---: |
| Qwen4 UD-Q4_K_XL, an expert | 34 / 251 | **162 / 438** | 36 / 253 |
| Qwen4 UD-Q4_K_XL, writes (two rounds) | 319, 320 tok/s | **229, 269 tok/s** | 331, 363 tok/s |
| Qwen4 UD-Q3_K_XL, an expert | | **158 / 382** | 28 / 239 |
| Qwen4 UD-Q8_K_XL, an expert | | 44 / 235 | 45 / 238 |
| NemoChonk MXFP4, an expert | | 43 / 489 | 45 / 491 |
| NemoChonk GSQ-RCO IQ2_XXS, an expert | | 91 / 471 | 96 / 472 |

With AVX-512 and 16 threads nothing was lost: 0.6.3 takes 29 microseconds for an expert of the 4-bit file and 24 for one of the 3-bit file, and with `lto = "thin"` 30 and 25.

## Experts on the SSD

An expert in the file is not in the order in which it is calculated. Putting it in order took longer than reading it: now 32 weights go at a time, and NemoChonk's experts in thirds on several threads. The bytes are the same; a test compares
every format with the old way, and `PYROCLAST_SUMS=1` compared every expert in memory with the file after each run.

`bench` with `--ram` as a limit, so this is an imitation of a PC with less RAM: `--ram 50` stands for 64 GB. All versions wrote the same prescribed texts, four of 400 tokens each.

| | Before | 0.6.4 |
| --- | ---: | ---: |
| Qwen3.8-Flash-Next UD-IQ4_XS, `--ram 50`, writes | 76.3 tok/s | **98.5 tok/s** |
| the same, the first short answer after the start | 44.3 tok/s | **58.2 tok/s** |
| the same, reads 2,000 tokens | | 69% faster |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_S, `--ram 50`, writes | 76.5 tok/s | **102.5 tok/s** |
| the same, reads 2,000 tokens | 807 to 1,070 tok/s | **1,217 to 1,739 tok/s** |
| the same, reads 16,000 tokens | | 3,164 tok/s (UD-IQ4_XS: 2,874) |
| NemoChonk GSQ-RCO IQ2_XXS, `--ram 16 --card 16`, writes | 82.7 tok/s | **111.6 tok/s** |
| NemoChonk MXFP4, `--ram 23`, writes | 94.7 tok/s | 93.1 tok/s |

"Before" is 0.6.3 with the fix for its crash at the start: 0.6.3 itself does not start with Flash-Next and so little RAM. NemoChonk's texts were not prescribed, and about 5 of its 35% are luck with the guesses. Its MXFP4 experts are only copied, so there is
nothing to gain.

**DeepSeek V4.1 Flash** has a third of its experts on the SSD even with 96 GB. In 24 pieces instead of 6, with 16 instead of 8 reads at a time, the drive delivers one in 0.87 instead of 1.11 ms. Two prescribed texts of 300 tokens, in turns:

| | Text 1 | Text 2 | Together |
| --- | ---: | ---: | ---: |
| 6 pieces | 42.3, 42.2 | 43.8, 45.4 | 43.3 tok/s |
| 24 pieces | 43.4, 44.6 | 46.3, 46.8 | **45.3 tok/s** |

## What earlier chats needed

The first 300 tokens after a start with Qwen3.8-Flash-Next and `--ram 50`, one prescribed text for each topic. The counts come from three other texts of 300 tokens and their prompts.

| | Nothing learnt | Learnt from the other topic | From the same | From both |
| --- | ---: | ---: | ---: | ---: |
| Code | 81.3 tok/s | 87.8 | 89.5 | 91.4 |
| Everyday questions | 77.7 tok/s | 80.4 | 82.4 | 79.9 |
| Experts from the SSD per token, code | 2.14 | 1.62 | 1.45 | 1.35 |
| The first prompt of 100 tokens, code | 0.60 s | 0.54 s | 0.44 s | 0.45 s |

One run each. Twice the same was done on the page, with `RAM at most` 48 GiB: one question, three others, a restart, and the first question again. The answer came with 60.3 instead of 52.5 tokens per second the first time, and with 59.8 instead of
59.0 the second time; the first word after 0.43 s both times instead of 0.69 and 0.68 s.

## The processor starts earlier

What an expert calculates with now goes to the processor while the graphics card is still choosing the experts; the choice follows in a short letter. With Flash-Next, the processor also calculates those experts of the draft head that are not on the
card. Prescribed texts, in turns, all experts in memory:

| | Before | 0.6.4 |
| --- | ---: | ---: |
| Qwen4 UD-Q4_K_XL | 312.4, 313.7 tok/s | **317.8, 317.6 tok/s** (+1%) |
| Qwen4 UD-Q8_K_XL | 224.0, 225.1 tok/s | **230.7, 230.0 tok/s** (+3%) |
| Qwen3.8-Flash-Next UD-IQ4_XS | 130.1 tok/s | **136.6 tok/s** (+5%) |

DeepSeek gained nothing from it (43.6 instead of 43.3 tok/s) and works as before.

## Checks

- 254 unit tests; the kernel tests on this card, and those of the changed parts as RDNA 4 and RDNA 2 (`as-rdna4`, `as-rdna2`). Built for all 13 chips and checked for Linux. No kernel spills more registers than in 0.6.3.
- The server test with Qwen4 UD-Q4_K_XL and NemoChonk MXFP4: all 49 checks passed.
- The server test with Qwen3.8-Flash-Next and `--ram 50`: 47 of 49. One was invalid Python in a file the model wrote. In the other, asked for two numbers from a list of 60,000 tokens after a cancelled request, it got one wrong. The same
  sequence was then right ten times out of ten, so the cause is not known.
- One kernel test fails with `--model flash-next`: `spill-test`, for old parts of a chat in RAM. It fails in the same way in 0.6.25 and 0.6.3.
