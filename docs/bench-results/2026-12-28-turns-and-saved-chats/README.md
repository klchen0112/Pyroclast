# Who comes first while a prompt is read, and chats on the SSD

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, version 0.6.25 before its release, one run each.

## `--turns` (#99)

NemoChonk in MXFP4, `--slots 4 --ctx 262144`. One answer is being written; after four seconds a prompt of 143,588 tokens comes. Reading goes on in portions of 2,048 tokens, and between two portions the answer is written.

| | 0.6.24 | `reading` (default) | `even` | `writing` |
| --- | ---: | ---: | ---: | ---: |
| The answer before that | 157.1 tok/s | 156.8 | 160.1 | 157.5 |
| The answer meanwhile | 34.2 tok/s | 34.7 | 59.5 | about 85 |
| The prompt | 56.4 s | 56.6 s | 78.1 s | about 2 minutes |
| Pauses in the answer, median | 556 ms | 556 ms | 568 ms | 583 ms |
| Longest pause | 657 ms | 649 ms | 744 ms | 762 ms |
| One turn of writing, on average | 247 ms | 247 ms | 542 ms | 1,085 ms |

With `writing` the answer ended by itself after 59 of about 70 turns, so its two numbers are worked out from the turns up to then: 144.7 tokens in 1,085 ms of writing and 583 ms of pause.
Within a turn the answer runs at 107 to 132 tok/s, not at its usual 157: the longer the turn, the nearer it gets.

## Chats that outlast a restart (#89)

Each time a document with a question was read, the program ended and started again, and the chat went on with a second question.

| Model | Chat | On the SSD | Restored in | First word after that | Reading it all took |
| --- | ---: | ---: | ---: | ---: | ---: |
| NemoChonk MXFP4 | 40,874 tokens | 0.51 GiB | 0.12 s | 0.13 s | 8.1 s |
| Qwen4 UD-Q4_K_XL | 44,398 | 1.24 GiB | 0.34 s | 0.24 s | 6.8 s |
| Muse Glimmer INT4 | 40,281 | 0.85 GiB | 0.28 s | 0.15 s | 28.5 s |
| Qwen3.8-Flash-Next UD-IQ4_XS | 25,410 | 1.09 GiB | 0.32 s | 0.35 s | 9.4 s |
| DeepSeek V4.1 Flash IQ2_XXS | 23,790 | 0.04 GiB | 0.02 s | 0.51 s | 13.0 s |

The files had just been written, so Windows may have had them in RAM still; from the SSD itself it takes longer. Other work was running during some of the reading.

**Is anything lost?** `pyroclast check` now saves a chat of 21,100 tokens, wipes everything, takes the chat back, saves it once more and compares all bytes. Then it writes 100 tokens and compares them with those written without all that.
Both were the same in all nine setups: NemoChonk MXFP4 and IQ2_XXS, Qwen4 UD-Q4_K_XL, Muse Glimmer INT4, Qwen3.8-Flash-Next UD-IQ4_XS and DeepSeek V4.1 Flash IQ2_XXS, and with `--kv-spill` NemoChonk, Qwen4 with `--kv int8` and Muse Glimmer.

**Why an answer can still be worded differently after a restart.** That comparison keeps the experts in place. After a restart others are on the graphics card, and card and processor round differently. The same happens without any restart: NemoChonk with `--slots 4` gave
another wording in two of three runs when a different long chat came in between, and Qwen4 in two of two.
