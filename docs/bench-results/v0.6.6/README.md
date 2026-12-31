# Pyroclast 0.6.6

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2. BetterBench was not run.

## Experts on the SSD: who gives up a place in RAM

When an expert comes from the SSD, another one has to leave RAM: the one that is missed least. Until 0.6.5 all 24,576 experts were looked at for every one that was missing. What a place is worth changes only at the end of a step,
so the 512 candidates of each size are now put in order once a step. If none of them can go, all are looked at as before. The idea is from [FasterFall](https://github.com/FasterFall) (#80).

`bench --temp 0 --learn off --pp 1500 --tg 300 --rounds 1`, in the order old, new, new, old, in tokens per second. `--ram` stands for a PC with less RAM.

| | Reads, 0.6.5 | Reads, new | Writes, 0.6.5 | Writes, new |
| --- | ---: | ---: | ---: | ---: |
| Flash-Next UD-IQ4_XS, `--ram 25 --reserve 2` | 393, 378 | 376, 378 | 54.7, 54.5 | **59.1, 59.0** |
| Flash-Next UD-IQ4_XS, `--ram 50` | 881, 882 | 895, 895 | 88.3, 88.5 | **91.8, 91.3** |
| DeepSeek GSQ-RCO IQ2_XXS | 353, 362 | 365, 370 | 54.9, 54.5 | 54.3, 54.8 |
| Qwen4 UD-Q8_K_XL, `--ram 25 --ssd on` | 3,427, 3,434 | 3,429, 3,437 | 203.2, 203.8 | 203.2, 203.4 |
| NemoChonk MXFP4, `--ram 32 --ssd on` | 2,085, 2,085 | 2,077, 2,092 | 144.6, 144.1 | 143.9, 144.9 |

Longer answers gain more with `--ram 25`, measured with a trial build of the same change: 53.3 to 61.0 with 400 words (201 guesses right in both), 62.9 to 74.9 with 600 (385 right in both).

Also tried from #80, without a clear gain on top of it: reading every guessed expert ahead, up to six a layer (60.3 to 60.8), and moving a guess up in the queue once it is needed (60.6).

## Not taken

#136 (NemoChonk's attention, search and dense kernels), its branch against 0.6.4, `--guess 0`, in turns. It gives the same results, but is not faster on this card:

| Prompt | Reads, 0.6.4 | Reads, #136 | Writes, 0.6.4 | Writes, #136 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 (rounds 2 and 3) | 5,259 to 5,395 | 5,198 to 5,358 | 131.4 to 131.9 | 130.6 to 131.4 |
| 16,384 | 5,567 to 5,627 | 5,518 to 5,636 | 129.0 to 129.5 | 127.1 to 127.3 |
| 64,000 | 5,368, 5,366 | 5,365, 5,357 | 124.4, 124.4 | 124.0, 124.1 |

## Drawing a word

`check` draws three words one after another with `top_p` 0.95 in 374 to 376 instead of 479 to 486 microseconds, and three at once in 128 to 140 instead of 156 to 158. `same` with Qwen4 UD-Q4_K_XL writes the same 150 words as before at temperature 0, 0.7 and 1.

## NemoChonk's picture reader in Q8_0

The file was made here from the BF16 one, with ggml's rounding. `eyes-test`: the products are off by at most 1.3e-5 of their mean size. A picture is read in 1.65 instead of 1.84 seconds, another one in 0.81 instead of 0.93.
What the model gets to see is 99.9% like that of the BF16 file on average, but single parts of a picture differ more (85% in the worst case): that is the rounding of the file. With enough RAM the BF16 file is the better choice.
The server test passes all 49 checks with it.

## The crash with nearly all RAM page-locked

Flash-Next GSQ-RCO IQ3_S (78 GB) with all 96 GB of RAM. Windows lets this PC lock about 76 GiB; 27.2 GiB of it is the word table. 0.6.4 and 0.6.5 end the same way.

| Experts page-locked | Result |
| ---: | --- |
| 47.7 GiB (1 GiB below the limit, as before) | error 719 at the first calculation, every time |
| 47.4, 47.1, 46.8, 46.4 and 44.0 GiB | works |
| 46.6 GiB (2 GiB below the limit, as now) | works, three starts out of three |

With the old margin and the new safety net the first start failed, and the second one locked less and worked.

## Checks

One PC with an RX 7900 XTX ran all of this. "RDNA 2" and "RDNA 4" are the kernels for those cards, run on this one; smaller cards and less RAM are set with `--card` and `--ram`. That is no proof for the real cards, nor for Linux.

- 268 unit tests. Built for all 13 chips and for Linux; no kernel spills more registers than before.
- The kernel tests, with the kernels for RDNA 2, 3 and 4: all pass.
- `check` with 11 model files, each with the kernels for RDNA 2, 3 and 4 (33 runs): all fine. The very large models ran with `--ram 60`.
- `same` with 16 smaller setups (cards of 8 to 20 GB, 16 to 50 GB of RAM, AVX2, 6 threads): 11 write identical text, with every expert as in the file. 5 are refused with a message, because the model does not fit.
- `tools/server_test.py` in 17 setups: 13 pass everything. In 4 a single check fails that depends on how long an answer or a thought happens to be: Muse Glimmer INT4 "context grows while writing" (3 times), Flash-Next "a limit that is not reached changes nothing" (once).
- Endurance: 5 clients at once with short, long, broken and cut-off requests, 1,229 in all, with 6 models; each engine was killed and started again at once. No crash, no wrong answer.
- The page: 32 checks in a browser.
- `bench` against 0.6.5 in turns: NemoChonk, Qwen4, Muse Glimmer, Flash-Next and DeepSeek read and write as fast as before.
- The changes for Linux (#138, `pyroclast.sh`) were only compiled here, and the logic of the script was tested with a stand-in for the engine. sonjek and D4rkTT ran theirs on Linux.
