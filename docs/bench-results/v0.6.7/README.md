# Pyroclast 0.6.7

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2. BetterBench was not run.

## Muse Glimmer INT4

By [fritanga](https://github.com/fritanga) (#140). `bench --temp 0 --learn off` with the same text, in the order old, new, new, old, in tokens per second.

| Prompt | Reads, 0.6.6 | Reads, 0.6.7 | Writes, 0.6.6 | Writes, 0.6.7 |
| ---: | ---: | ---: | ---: | ---: |
| 32 (last 4 of 8 rounds) | 563 to 566 | **685 to 688** | | |
| 600 (rounds 2 and 3) | 1,678 to 1,680 | **1,761 to 1,778** | 252 to 510 | 253 to 511 |
| 12,000 | 1,642 to 1,702 | **1,714 to 1,768** | 264 to 326 | 263 to 327 |

How fast it writes depends on the text, so the rounds differ. The same rounds are equally fast in both versions.

## Muse Glimmer on RX 6000

By [de0rc](https://github.com/de0rc) (#151), measured on an RX 6800 XT with `--kv int8`: reads 42 to 66% faster, and a writing step takes 41 to 53% less time. There is no such card here. Its kernels ran on the RX 7900 XTX, where they give the right results.
Two things differ from the pull request: a part for `int8` that rounded more than the other cards' kernels is left out, and the kernel for old context in RAM adds up in the same order as the normal one. The speed was not measured again after that.

## Others

The same way, with a prompt of 4,096 tokens and 512 written, 3 rounds in each of two runs (reading with NemoChonk: rounds 4 to 12 of 12):

| | Reads, 0.6.6 | Reads, 0.6.7 | Writes, 0.6.6 | Writes, 0.6.7 |
| --- | ---: | ---: | ---: | ---: |
| NemoChonk MXFP4, average | 5,163, 5,183 | 5,167, 5,178 | 244 | 250 |
| Qwen4 UD-Q4_K_XL (rounds 2 and 3) | 7,868 to 7,930 | 7,805 to 7,914 | 301 to 342 | 296 to 343 |

NemoChonk writes a little differently in every run, so the difference in writing means nothing.

**NemoChonk with Mistral's recommended values** (#154): `bench --pp 8000 --tg 600 --rounds 5`, four runs in turns. With `temperature` 0.7 and `top_p` 0.95 it wrote 201 and 206 tok/s on average, with 1.0 and 1.0 it was 187 and 188: words that are less
likely are harder to guess ahead. That is why 0.7 and 0.95 stay the default.

## Not taken

- **#149** (Muse Glimmer's checkpoints on a second stream), against 0.6.5 with 8,000 tokens: reads 1,666 to 1,675 instead of 1,669 to 1,676, writes 275 to 336 instead of 288 to 341. No gain here, and it needs one more hardware queue.
- **#147** (picture readers read from the file each time), against 0.6.5: a picture takes 2,101 to 2,132 instead of 2,071 to 2,089 ms with NemoChonk and 757 to 773 instead of 746 to 750 ms with Qwen4. That was with the file in Windows' cache. It saves 3 and 0.8 GiB of RAM.

## Checks

One PC with an RX 7900 XTX ran all of this. "RDNA 2" and "RDNA 4" are the kernels for those cards, run on this one; smaller cards and less RAM are set with `--card` and `--ram`. That is no proof for the real cards, nor for Linux.

- 284 unit tests. Built for all 13 chips and for Linux.
- The kernels of all models but Muse Glimmer are the same as before on RX 7000 cards, instruction for instruction.
- Nine kernel tests, each with the kernels for RDNA 2, 3 and 4: all pass. New in `mix-test`: the kernels for LoRA adapters against the same sums in f64 (off by 1e-7 at most). No real adapter was tried here.
- `check` with Qwen4 4-bit and NemoChonk: the same numbers as 0.6.6 with the same text. New: an answer whose scores are no numbers, and one that an expert from the SSD comes too late for, end at once, and the next answer is whole.
- `tools/server_test.py` in 9 setups: NemoChonk, Qwen4 and Flash-Next pass all 50 checks, and so do the runs with several chats. With Muse Glimmer INT4 the check "context grows while writing" fails, as in earlier versions: it depends on how long an answer happens to be.
- `same` on smaller setups with AVX2 and 6 threads: NemoChonk with 16 GB of graphics memory and 50 GB of RAM, Qwen4 4-bit with 12 and 32, Qwen4 8-bit with 16 and 32, Muse Glimmer in 3 bits with 16 and in 4 bits with 20 GB all write identical text with and
  without guesses. Flash-Next with 16 GB of graphics memory and 32 GB of RAM did not start: another test filled the card at that moment. It was not repeated; with 0.6.6 the same setup works.
- `check` with Flash-Next and DeepSeek was not run for this version.
- Docker, `--threads` above 16 and the changes for Linux were not run here.