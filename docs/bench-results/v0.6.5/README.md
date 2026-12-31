# Pyroclast 0.6.5

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM (6000 MT/s), WD_BLACK SN850X, Windows 11, ROCm 10.2. BetterBench was not run with this version. Numbers from other PCs are marked as such; they come from the authors of the pull requests.

## Against 0.6.4

`bench --temp 0`, two rounds a run, in the order old, new, new, old. Averages of these four rounds, in tokens per second. Reading: 16,000 tokens, with Muse 8,000. Writing: 300 tokens.

| | Reads, 0.6.4 | Reads, 0.6.5 | Writes, 0.6.4 | Writes, 0.6.5 |
| --- | ---: | ---: | ---: | ---: |
| NemoChonk MXFP4 | 5,570 | 5,555 | 226.8 | **228.3** |
| Qwen4 UD-Q4_K_XL | 8,174 | 8,155 | 337.4 | 337.3 |
| Muse Glimmer INT4 | 1,685 | 1,687 | 260.9 | **263.6** |
| Qwen3.8-Flash-Next UD-IQ4_XS | 3,743 | 3,732 | 102.5 | 101.7 |

Reading long prompts stayed the same, within what two runs differ. Both versions wrote the same texts, except for the second one with Flash-Next; for that model only the first text counts. DeepSeek V4.1 Flash was not compared: nothing it runs with changed.

## Muse Glimmer: short messages

A prompt is multiplied in tiles of 128 tokens, and a message of 20 tokens paid for the whole tile. Prompts of up to 48 tokens, and what is left over at the end of a longer one, now have kernels of their own (from #90). Muse Glimmer INT4, tokens per second:

| Tokens in the prompt | Before | 0.6.5 |
| ---: | ---: | ---: |
| 20 | 215 | **345** |
| 30 | 318 | **500** |
| 45 | 483 | **575** |
| 100, 1,000 and 8,000 | | the same |

Put into the normal kernels, the same idea made prompts of 48,000 tokens 1.3% slower, so these did not change: their machine code is the same as in 0.6.4.

## NemoChonk: what was taken from #132

- **Taken:** attention over short chats in a kernel of its own, and the sums over the values in four parts, which need fewer registers.
- **Not taken: no skipping of empty groups in prompts.** On the author's PC (Ryzen 7 3700X, card limited to 275 W) it made long prompts 7 to 9% faster. On this one it made them 1.5% slower, three rounds a run:

| Reads, tok/s | With skipping, as in 0.6.4 | Without |
| --- | ---: | ---: |
| 16,000 tokens | 5591, 5586 | 5508, 5501 |
| 32,000 tokens | 5504, 5484 | 5407, 5392 |

- **Not taken: one list of columns for all parts of an expert.** With AVX-512 and 32 words an expert it was about 5% slower on this PC, and equal otherwise.

## NemoChonk in 2 and 3 bits

[ppkrol](https://github.com/ppkrol) measured 7 to 27% faster writing with the 3-bit file on a Ryzen 7 5800X3D ([details](../2026-12-29-nemochonk-iq-faster/README.md)). Here the 2-bit file GSQ-RCO IQ2_XXS was compared, with
`--card 16 --simd avx2 --threads 8` in place of such a PC and without guesses, so that every step does the same work. Two rounds a run, in turns:

| Writes, tok/s | Round 1 | Round 2 |
| --- | ---: | ---: |
| before | 153.8, 153.2 | 155.9, 155.6 |
| 0.6.5 | **158.0, 157.6** | **163.4, 163.2** |

With the whole card and AVX-512 it is as fast as before: hardly any expert is left to the processor then.

## The crash with one layer of its own size

If experts are on the SSD, Pyroclast reads those that the next layer will probably need early, and gives up others for them, but none of that layer. A file in which one layer's experts have a size that no other layer has left nothing to
give up, and 0.6.4 ended with "no place in RAM for an expert from the SSD". [FasterFall](https://github.com/FasterFall) found it with 32 GB of RAM (#80). There is no such file here, so a program was built that treats one layer of
Qwen3.8-Flash-Next UD-IQ4_XS that way: with `--ram 25`, 0.6.4's code ended with that message in the first answer, 0.6.5's wrote both texts, and all 25,088 experts had the bytes of the file.

## Longer pieces with experts on the SSD

NemoChonk MXFP4, `--ssd on --ram 32`, a prompt of 65,536 tokens: 4,767 to 4,946 tok/s with the usual 8,192 tokens at a time, **5,235 to 5,265** with `--chunk 32768`. Writing stays the same. On the author's PC, an RX 7900 XT with 32 GB of RAM, 134,000 tokens
went from 2,366 to 3,565 tok/s (#112). Every expert was compared with the file afterwards, with four models: 65,792 experts, all equal.

## Checks

- 264 unit tests. Built for all 13 chips and checked for Linux; no kernel spills more registers than in 0.6.3.
- The server test: 49 of 49 checks with NemoChonk MXFP4 and IQ2_XXS, Qwen4 UD-Q4_K_XL, Qwen3.8-Flash-Next UD-IQ4_XS and DeepSeek V4.1 Flash IQ2_XXS; 46 of 47 with Muse Glimmer INT4, where "context grows while writing" fails as in earlier versions. With four
  chats at once all 9 checks with NemoChonk, Qwen4 and Muse Glimmer in 4 and in 3 bits.
- `check` and `same` with Muse Glimmer and NemoChonk (MXFP4 and IQ2_XXS): same best token, same text with and without guesses.
- LAN access: tried on the page with a running model, over the PC's own network address. Pages of other websites cannot switch it, and it is closed again when it is off.
- **Not tried here:** Docker and the AUR package (no Linux PC), and the changes for RX 6000 and RX 9000 on a real card. Those were imitated on the RX 7900 XTX or only compiled; their speeds are the authors'.
