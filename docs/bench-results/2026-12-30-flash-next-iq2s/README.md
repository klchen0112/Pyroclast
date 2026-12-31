# Qwen3.8-Flash-Next: experts in IQ2_S as small as in the file

For [issue 157](https://github.com/AlienTekOrigin/Pyroclast/issues/157): UD-IQ3_XXS reads prompts slower than Strata on a PC with 61 GB of RAM and the model on a USB drive.

**Cause.** In 47 of the 48 layers of this file gate and up of every expert are IQ2_S, 2.56 bits per weight. Pyroclast kept them with 4.6: an expert took 2.84 MB instead of 1.97, all of them 65.1 GiB instead of 45.2. So many of
them had no place in RAM or VRAM and stayed on the drive, and every other one took longer over PCIe. Now they lie in memory with the bits of the file (`IQ2_T` in `src/qwen4/kq.rs`, `A_IQ2T` in `kernels/any.h`). Nothing is rounded.

One PC: Radeon RX 7900 XTX, Ryzen 7 5800X3D (AVX2), 64 GB of RAM, Windows 11, Kingston KC3000, version 0.7.1.
Model: `takanori-ishikawa/Qwen3.8-Flash-Next-Abliterated-UD-IQ3_XXS-GGUF`, draft head `shared-Q8_0` from Unsloth. The formats are those of Unsloth's UD-IQ3_XXS.

`bench --ctx 262144 --chunk 16384 --park 0 --kv int8 --guess 3 --slots 2 --threads 6 --reserve 3.5 --ram 44 --learn off --pp 32768 --tg 128`, one after the other. Before: `ab-before.txt`, `final-before.txt`. After: `ab-tight.txt`, `final-1.txt`, `final-2.txt`; the first of these is from before a correction to what is fetched ahead while writing. The waiting is from the two `ab` runs, with `PYROCLAST_STAMPS=1`:

| | Before | After |
| --- | ---: | ---: |
| Experts on the SSD | 7,653 | **867** |
| Experts in VRAM | 5,659 | **7,656** |
| One expert over PCIe | 111 us | **82 us** |
| Waiting for experts, per chunk of 16,384 tokens | 2.35 and 1.95 s | **0.56 and 0.29 s** |
| Reads 32,768 tokens | 2,185, 2,187 tok/s | **2,705, 2,698, 2,639 tok/s** |
| Writes 128 tokens | 31.5, 31.5 tok/s | **44.8, 34.9, 42.9 tok/s** |

The guesses differ from run to run, so the speed of writing is less certain than that of reading. These 128 tokens go on with program source right after a long prompt, which is a hard case.

## Writing in ordinary chats

`tune --set guess --reserve 3.5 --ram 44 --park 0 --learn off --n 250`: the mean of four chats (an explanation with a story, Python code, a comparison of databases, German instructions), twice in a row (`tune-w-*.txt`):

| | First round | Second round | Experts of a pass read from RAM |
| --- | ---: | ---: | ---: |
| Before (`--to 5,5`) | 49.5 tok/s | 54.6 tok/s | 245, 248 |
| After (`--to 5,5`) | **77.4 tok/s** | **80.9 tok/s** | 118, 121 |
| After, flags of the issue (6 threads, 2 slots, `--kv int8`, `--chunk 16384`, `--to 3,3`) | 66.0 tok/s | 64.9 tok/s | 148, 152 |

One expert with one token takes the processor longer than before (98 instead of 88 us in these runs): its weights have to be looked up in a codebook. Fewer experts outside VRAM outweigh that.

## What the drive does

Before the change, with only the number of experts on the SSD or the speed of the drive changed. The slow drive is imitated: every read waits until a drive of that speed would have delivered it.

| Experts on the SSD | Drive | Reads |
| ---: | --- | ---: |
| 7,653 | as it is | 2,165 tok/s |
| 9,861 | as it is | 2,201 tok/s |
| 11,541 | as it is | 2,343 tok/s |
| 7,653 | 4.4 GB/s | 2,002 tok/s (16,384 tokens) |
| 7,653 | 1.8 GB/s | 1,532 tok/s (16,384 tokens) |

A fast SSD keeps up, a slow drive does not. The PC of the issue has 1,896 experts on a drive with 0.45 to 1.1 GB/s: a quarter of the experts here at a quarter of these speeds.
**That PC itself was not measured.** By their size all experts should fit into its RAM and VRAM now. The word table for the layers (26.8 GiB) stays on its drive as before.

`--reserve 1`, as in the issue, is too little on Windows: the card was overfull and read 688 tok/s (`before.txt`). On Linux that may be different.

## Checks

- `cargo test --release`: 327 passed. New: every weight is the one of `iq.rs` to the last bit; what is fetched ahead stays inside of an expert.
- `kq-test --model flash-next`: 610 comparisons with f64 passed, also as RDNA 4 and as RDNA 2 (`as-rdna4`, `as-rdna2`).
- The kernels of all 20 other sets are the same, instruction for instruction. In `qwen4g` those of experts and of the table changed; no kernel spills more registers.
- `tools/server_test.py` with pictures and the draft head: all 51 checks passed.
- `check`: 12 of 12 best tokens at 3,000 and 5,000, identical bits for 2 to 6 tokens per pass. `PYROCLAST_SUMS=1`: all 25,088 experts have the bytes of the file.
- `same --at 5000`: in 2 of 4 runs with 200 words the first text at temperature 0 differed from the second after 99 and 182 words, without any guessing; in 2 runs of the version before it did not. The reason is not new: experts that return to the card after a prompt arrive while the answer is
  being written, so whether card or processor calculates one depends on time, and they round differently. Counted in both versions: the first run after a prompt has other experts outside VRAM than the next two, and the same once
  `rebalance` waits for its copies.

**Not tested:** AVX-512 (this processor has none; the unpacking is shared with AVX2), Linux, other cards, and other files of Flash-Next, whose expert kernels were compiled anew.
IQ2_XS, IQ2_XXS and IQ1 are still kept with 4.6 bits.
