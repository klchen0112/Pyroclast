# NemoChonk's 3-bit file writes faster, 29 December 2026

`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S` (ISTA-DASLab, 37.2 GiB) wrote slower than the larger MXFP4 file (Uncensored, Xylolabs, 49.7 GiB) on a PC whose processor has only AVX2, although more of its
experts are on the card. Now it writes faster than that file. No number is calculated with fewer bits than before.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D (8 cores, AVX2), 64 GB of DDR4-3000, Windows 11, ROCm 10.2. Version 0.6.4 (commit `7c87ef6`), without and with this change. `--reserve 3 --park 2 --learn off`.

## Writing, by kind of text

Tokens per second, three texts of up to 500 tokens for each kind, temperature 1, top-p 0.95, without thinking: all their tokens divided by all their time. Mean of two starts, the three taking turns.

| | Prose, English | Prose, Polish | New code | JSON |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S before | 150 | 154 | 117 | 159 |
| **IQ3_S now** | **161** (+7%) | **168** (+9%) | **149** (+27%) | **187** (+18%) |
| MXFP4, for comparison | 151 | 162 | 134 | 174 |

Milliseconds per pass and tokens per pass, second start. The two files are different versions of the model and guess differently, so the tokens belong to the times:

| | Prose, English | Prose, Polish | New code | JSON |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S before | 11.1 (1.65) | 10.4 (1.60) | 20.2 (2.44) | 18.8 (2.96) |
| IQ3_S now | 10.1 (1.62) | 10.0 (1.69) | 15.0 (2.38) | 16.7 (3.05) |
| MXFP4 | 10.4 (1.59) | 9.6 (1.58) | 17.0 (2.36) | 17.2 (3.04) |

In Polish prose a pass still takes 0.4 ms longer than with MXFP4, but has more tokens in it.

## Reading

`bench`, IQ3_S, the second and third of three rounds, two starts:

| | 8,192 tokens |
| --- | ---: |
| before | 4,456 to 4,478 tok/s |
| now | 4,528 to 4,549 tok/s |

## What changed

- **The experts on the processor.** An expert that is not on the card takes about 97 instead of 119 µs (MXFP4: 66). The signs of the weights are shifted into place, 8 at a time, where they came from a table for
  every 8 weights, and four indices are read at once. The weights are the same to the last bit.
- **Smaller pieces.** The second matrix of an expert is shared out in 24 pieces, not 6. A layer often misses one or two experts alone, and then some of the 8 threads had nothing to do.
- **Guesses from the signs of the output layer,** as MXFP4 files have since 0.6.3: this file has that layer in Q4_K, and the kernel that calculates the finalists could not read it. A pass takes about 0.25 ms less.
- **The processor gets more experts of a prompt** (`IQ_COST`), because it is done with them sooner.

Every format by itself, one core with weights from its cache, nanoseconds per 256 weights with one token (`iq::tests::speed`, 16 blocks per row; the old code as in 0.6.3):

| | IQ3_S | IQ3_XXS | IQ2_S | IQ2_XS | IQ2_XXS | IQ1_M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 31.8 | 32.3 | 29.3 | 29.2 | 26.7 | 21.7 |
| now | 23.7 | 26.2 | 24.3 | 24.7 | 21.0 | 21.9 |

Processors far from this one's speed are timed at the start, as before. No other processor was tried, and no other file with i-quants; their formats share the code and are covered by the tests.

## Tried without success

With version 0.6.3.

- **Leaving out columns that meet a zero.** 85% of the inputs of the second matrix are zero, and 54% of all fours of columns meet nothing else. A version that looked up only the others was right and faster than the
  old code, but no faster than the new one that calculates everything: row after row, all numbers have to come from RAM either way. It would take another order of the numbers in RAM and on the card.
- **Reading the next projection while the pass waits for the processor** (`d_merge_ahead`): 11.49 ms per pass with it and 11.50 without. These projections are half as large as in 8 bits.
- **Other distances for fetching ahead:** no difference.

## Checks

| | |
| --- | --- |
| `cargo test --release` | 255 pass |
| `iq-test`, now also with the finalists of an output layer in Q4_K | pass |
| `check`, both files | pass, 2 to 8 tokens per pass identical to the last bit |
| `same --at 5000`, both files | 200 of 200 identical at temperature 0, 0.7 and 1 |
| `tools/server_test.py`, IQ3_S | all 49 checks pass |
| Kernels for gfx1100 against 0.6.4 | `nemochonk` is the same, instruction for instruction. In `nemochonki` and `nemochonkm` only `d_finalists` changed. No more registers are spilled. `nemochonka` was compared with 0.6.3, whose source is the same: no difference |

Not built for other chips, and not run as `as-rdna2` or `as-rdna4`.

## Files

`raw/`: every answer's tokens and seconds, the outputs of `check`, `same` and the server test. `cargo test --release ram_speed -- --ignored --nocapture` times experts from RAM with all threads, in ten seconds.
