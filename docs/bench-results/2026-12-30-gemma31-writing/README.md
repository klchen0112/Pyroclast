# Gemma 4 31B writes 8 to 15% faster

Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D (AVX2), 64 GB DDR4-3000, Windows 11, ROCm 10.2. `serve --reserve 2.5 --ctx 16384 --learn off`, one chat, temperature 0.7, top-p 0.95, no thinking.
[writing.py](writing.py): two texts of up to 300 tokens for each kind, the same seeds, old and new in turns, two runs each. All tokens divided by all their time, in tok/s; the single answers are in `raw`.

| | Prose, English | Prose, Polish | Code | JSON | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Q4_K_S (Unsloth)**, 0.7.1 | 76.0 | 74.5 | 130.2 | 182.1 | 100.6 |
| now | 86.8 | 78.5 | 150.6 | 211.2 | **112.2** |
| **LuneLight v1.1 i1-Q4_K_S**, 0.7.1 | 71.2 | 67.5 | 116.4 | 201.9 | 94.3 |
| now | 82.9 | 75.4 | 138.9 | 225.0 | **108.2** |
| **QAT UD-Q4_K_XL (Q4_0)**, 0.7.1 with #179 | 83.4 | 80.5 | 151.9 | 243.9 | 114.0 |
| now | 88.3 | 88.3 | 164.4 | 257.6 | **122.6** |

The QAT file only loads with #179, which is not part of this change; both of its rows were measured with it.

## What changed

- **Guesses that are worked out anyway are used.** Two were queued ahead and thrown away when the row ended. Now it is one, and it goes into the pass if it is right with a chance of 10%, as long as the pass keeps its faster kernels (8 tokens). `tune`: 7 to 11%, depending on the file.
- **The sums of the inputs that Q4_K needs are there already.** Every group worked them out anew. Now the kernel that writes the inputs writes their sums too, as with Muse. Gate and up: 216 to 187 us in passes of more than 8 tokens, 169 to 163 us in others. Nothing changes for Q4_0. Only on RDNA 3.
- **The draft model's 8 bits become 4 while loading.** It is right as often (3.57 against 3.58 and 3.73 against 3.75 tokens per pass, 2,800 tokens each), writing is 5% faster, and 0.23 GiB of VRAM are free. It decides nothing about the text.

`PYROCLAST_STAMPS=1` now prints the GPU's time per step of an answer for this model too.

## Without success

- A higher or lower chance for passes of more than 8 tokens, and other values of `--bar`: within the noise.
- Three or four steps on their way from memory instead of two (`MIX_RING`), more groups for the matrices `out` and `down`: the same time.
- The small draft model of the QAT file with Q4_K_S (91 instead of 112 tok/s), and that of Q4_K_S with the QAT file (74 to 79 instead of 116 to 125): each fits its own model only.
- The new rule for guesses with the 26B-A4B: 301 instead of 305 tok/s, so it keeps the old one.

## Checked

With #179 merged:

- `check` at 1,500 and 4,090 tokens and `same --at 900,5000` with all three files: passes of 2 to 16 tokens identical to the last bit, mean KL at most 0.00006 between reading and writing, 200 of 200 tokens identical at temperature 0, 0.7 and 1
- With Q4_K_S also `same --slots 2`, `--kv int8` and `PYROCLAST_PROMPT=exact`
- `cargo test --release` (323), `gemma-test`, `mix-test`, `tools/server_test.py` with the QAT file, pictures and `--slots 2` (60 checks)
- Kernels of Muse, the 26B-A4B and both draft models: the same instructions as before on gfx1030, gfx1100 and gfx1200. No register spills on gfx1100
- 26B-A4B: `same` passes, and it is as fast as before (308 and 310 tok/s in both versions)

Again without #179, on 0.7.1 with this change alone: `cargo test --release` (322), `gemma-test`, `mix-test`, and with Q4_K_S and LuneLight `check --at 1500` and `same --at 900,5000`. `writing.py` with Q4_K_S, two runs each in turns: 97 before, 109 now.

Not tested: other graphics cards, Linux, `--kv-spill`.
