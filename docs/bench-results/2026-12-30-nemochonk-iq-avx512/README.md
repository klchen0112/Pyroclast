# NemoChonk with i-quants on processors with AVX-512, 30 December 2026

While writing, the processor calculates the experts that are not on the card, and the card waits for it. For i-quants that was done with AVX2 on every processor. Processors that have AVX-512 with VBMI and GFNI
(Zen 4 and later, some of Intel's since Ice Lake) now have kernels of their own for IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S. No weight is rounded or left out.

One file on one PC: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S` (ISTA-DASLab, 37.2 GiB) with the MXFP4 draft head. Radeon RX 7900 XTX (24 GB), Ryzen 7 7800X3D (8 cores), 64 GB of DDR5-6000, Windows 11,
ROCm 10.2. Version 0.7.1 (commit `26b56d0`), without and with this change, built the same way, `--reserve 4`: 6,240 of 14,336 experts on the card.

## `tools/bench.py`

`--park 2 --learn off`, two starts of each version in the order before, now, now, before. Tokens per second, median of the six answers (lowest to highest):

| Case | | before | now | |
| --- | --- | ---: | ---: | ---: |
| short, 45 tokens | reads | 221 (208 to 250) | 265 (249 to 342) | +20% |
| | **writes** | 164.9 (142.7 to 179.1) | **192.4** (179.0 to 197.5) | **+17%** |
| prompt-4k | reads | 4,162 (4,102 to 4,240) | 4,231 (4,213 to 4,248) | +2% |
| | **writes** | 153.2 (152.2 to 160.1) | **177.2** (170.7 to 179.0) | **+16%** |
| prompt-16k | reads | 4,635 (4,598 to 4,725) | 4,616 (4,587 to 4,762) | the same |
| | **writes** | 143.1 (139.2 to 150.1) | **169.8** (165.9 to 171.9) | **+19%** |

It is the passes that got shorter, not the guesses better. Means of the same answers, from the server's log:

| Case | ms per pass, before | now | | tokens per pass, before | now |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 13.5 | 11.7 | -14% | 2.18 | 2.23 |
| prompt-4k | 13.3 | 11.5 | -14% | 2.05 | 2.03 |
| prompt-16k | 13.7 | 12.0 | -12% | 1.98 | 2.04 |

The sanity checks pass in all four runs, 12 of 12.

## Long chats

The source code of this project as the prompt, then questions as an agent asks them: a review, the architecture, unit tests, each with two seeds and up to 1,200 tokens (`raw/long.py` with 261,000
and 675,000 characters, temperature 1, top-p 0.95, `reasoning_effort` high). Every row from a fresh start of each version. Means of six answers:

| Tokens in the prompt | tok/s, before | now | | ms per pass, before | now | | tokens per pass, before | now |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 95,000 | 149.6 | **163.9** | **+10%** | 12.5 | 11.3 | -9% | 1.86 | 1.85 |
| 226,000 | 132.1 | **153.5** | **+16%** | 13.1 | 11.7 | -10% | 1.73 | 1.80 |

The longer prompt was also read in the start that had answered the first six questions before (`raw/long-2-now.jsonl`): 152.6 tok/s.

## Other measurements

One start each, except where it says otherwise.

| | before | now | |
| --- | ---: | ---: | ---: |
| `tune --set swaps --to 16,16,16 --n 300`, four chats, temperature 0.7, three times: ms per pass | 11.1 | 10.1 | -9% |
| of that, the processor | 4.9 | 3.1 | -36% |
| `bench --pp 4096 --tg 500 --rounds 10`, source code that repeats itself: ms per pass (3.2 and 3.4 tokens) | 14.9 | 14.2 | -5% |
| an expert from RAM, all 8 threads, µs with one token (`PYROCLAST_PACE=1`, three starts) | 100 to 112 | 44 to 45 | -59% |
| with 32 tokens, where it is the same code | 525 to 534 | 526 to 533 | |
| with `--simd avx2`, one token (two starts) | 102 | 100 to 104 | |
| with `--simd avx2`, 32 tokens | 518 to 528 | 522 to 528 | |

The more experts are on the card, the less there is to gain. Where the model goes on writing the source code itself after 100,000 tokens of it (`bench --pp 100000 --tg 500 --rounds 3`) 93 to 95% of them were, and
there was no clear difference: 197, 192 and 282 tok/s
before, 197, 188 and 263 with a build of this change in which only `IQ512_COST` was another.

## Every format by itself

One core with weights from its cache, nanoseconds per 256 weights with one token (`iq::tests::speed`, 16 blocks per row, two runs of each version in turns):

| | IQ3_S | IQ3_XXS | IQ2_S | IQ2_XXS | IQ2_XS | IQ1_M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 20.9 | 20.1 | 21.3 | 17.1 | 19.8 | 18.7 |
| now | 12.0 | 12.1 | 16.8 | 14.6 | 19.9 | 18.6 |
| 32 tokens at once, before | 150 | 147 | 147 | 146 | 147 | 144 |
| now, the same code | 152 | 150 | 152 | 147 | 149 | 147 |

So a file with more IQ2 in it gains less. Of the 56 expert matrices of the IQ3_S file 49 are IQ3.

## What changed

- **Codebooks in tables of bytes.** The weights of these formats have few sizes: 8 with IQ3_*, no more than 4 with IQ2_*. So an entry of a codebook is a few half bytes, and `vpermi2b` looks up 64 bytes at a time. The
  signs go into the upper bit of every half byte. From there on it is as with MXFP4: half a byte picks one of 16 floats.
- **The inputs are turned once**, 16 rows of 16 into columns. So the eight half bytes of a doubleword belong to weights that share a scale, and the scales come in once per 256 weights.
- **`IQ512_COST`** tells the split of a prompt what an expert takes now: 45 instead of 60 µs with few tokens, the same as before with many.
- AVX2 stays as it was for all other processors, with `--simd avx2`, for IQ2_XS and IQ1_M, and for more than 6 tokens of a prompt at once.

The products are added in another order than with AVX2, so the last bits differ. Against the exact sums in FP64, relative to the size of their terms, the new kernels are at most 3.7e-7 off, and those with AVX2 5.6e-7
(test `avx512_and_avx2_against_the_exact_sums`). Within the new kernels it does not change a bit how many tokens or rows are calculated at once.

## Tried without success

With trial builds, whose output is not kept here.

- **BF16 dot products:** no faster, because then RAM is the limit, and they round more than the tests allow.
- **Other distances for fetching ahead:** no difference.
- **Sharing the missing experts evenly among the layers:** worth less than 0.4 ms of a pass, by calculation.
- **The 96 MB of L3 cache:** of the experts read from RAM only 2.2% would still be in it from an earlier pass (2,109 recorded passes, simulated).
- **Giving the processor more of a prompt** (`IQ512_COST` of 20 µs): prompts of 512 tokens from four different texts in turns took 3% less time, but the first one after loading 13% more.

## Checks

| | |
| --- | --- |
| `cargo test --release` | 322 pass, one of them new |
| `check` | pass, 2 to 8 tokens per pass identical to the last bit, the same best token 12 of 12 at all seven positions |
| `same --at 5000` | 200 of 200 identical at temperature 0, 0.7 and 1 |
| `tools/server_test.py`, with pictures | all 51 checks pass, before and now |

Not tested: Linux, other cards, other processors (none from Intel), other files with i-quants.

## Files

`raw/`: `results.json` and the server's log of the four runs of `tools/bench.py`, numbers and logs of the long chats, and the output of the other commands. `bench-100000-other-cost.txt` is the run with the other `IQ512_COST`.
`tune-pr189.txt` is the same `tune` with #189 instead of this change, `tune-both.txt` with both and an AVX-512 version of #189's `col4_piece` that is not part of this change.
