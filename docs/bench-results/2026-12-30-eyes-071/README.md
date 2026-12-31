# Picture readers in RAM by default, file streaming when RAM is short on 0.7.1

30 December 2026. Branch rebased onto upstream `26b56d0` (Pyroclast 0.7.1, tag `v0.7.1`). The earlier 0.6.8 evidence is kept in [2026-12-29-eyes-068](../2026-12-29-eyes-068/README.md), and the 0.6.6 evidence in [2026-12-29-eyes-066](../2026-12-29-eyes-066/README.md). The behavior is unchanged: the NemoChonk and Qwen4/Flash picture readers stay in page-locked RAM by default, as in 0.6.5, and only read their weights from the GGUF file on demand when RAM is short. `--eyes-memory auto|ram|file` selects the policy; `auto` is the default and leaves 512 MiB free besides the reader's size. Muse Glimmer, DeepSeek and Gemma 4 keep their reader in RAM.

The rebase resolved conflicts in `src/main.rs` (0.7.1's chunk limit, Gemma 4 guess default and copy setting) and `src/picture.rs` (0.7.1's Gemma 4 reader dispatch and Flash reader memory argument). Gemma 4's new picture reader in `src/gemma/eyes.rs` now returns the shared `Result` from `Reader::read`, and `src/gemma/dense/engine.rs` propagates `prepare`/`read` errors through the shared `Engine` trait; Gemma 4 still loads its reader into RAM and ignores `--eyes-memory`.

This update also fixes issue #162. `pins::ready()` now records that the model start has finished. A later `mem::lock`, such as the picture reader loading on the first picture, no longer writes a new `trying` line to `page-lock.txt`. Before, that line was never cleared and the next normal boot counted it as a failed start, cutting the page-lock limit by a quarter. The new unit test `a_lock_after_ready_is_not_a_start` checks the ready path. After the Qwen4 and NemoChonk picture runs and the multi-slot server run below, no `page-lock.txt` remained; the old 0.6.8 file left by the picture reader contained `trying 29.87`.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time.

- Branch binary SHA-256: `e49d386f14496e14d8671260cd38f91be5e994ea1406d57157a3705a5f99371d`.

## Build and tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: **323 passed, 0 failed, 25 ignored**. [cargo-test.txt](cargo-test.txt) (One parallel test run hit the existing `the_network_port_exists_only_while_it_is_on` timing check once; the check passed alone and the full rerun above passed.)
- `pyroclast eyes-test`: **PASS**, products within 1.27e-5 of the mean size. [eyes-test.txt](eyes-test.txt)
- `pyroclast see ... --eyes-memory ram|file|auto` for NemoChonk BF16, NemoChonk Q8_0 and Qwen4 BF16: all exit 0; outputs are byte-identical across all modes and match the 0.6.8 outputs ([logs](#log-files)).
- Engine path: Qwen4 Unbound IQ3 `chat` with the Qwen4 BF16 picture reader and `docs/img/page-chat.png` exited 0 with both `--eyes-memory auto` (RAM, 0.8 GiB) and `--eyes-memory file` (file on demand); with `--guess 0 --temp 0 --n 8` both generated the same 8 tokens, byte for byte, SHA-256 `cd3684de3eff891dd592cfe3d6c1e85956d288e4fd960be7ed78b26973873b7a`. [qwen-engine-auto-noguess.log](qwen-engine-auto-noguess.log), [qwen-engine-file-noguess.log](qwen-engine-file-noguess.log)
- Engine path: NemoChonk Nano 95B `chat` with the BF16 NemoChonk picture reader and `docs/img/page-chat.png`, `--eyes-memory auto --guess 0 --temp 0 --n 8`, printed `picture reader in RAM (3.1 GiB)` and exited 0. [nemo-engine-auto.log](nemo-engine-auto.log)
- Low-RAM fallback: under `ulimit -v 7000000`, `pyroclast see ... --eyes-memory auto` failed to allocate the reader buffer, printed `RAM is short: not enough RAM for 3.1 GiB; reading the picture reader from the file on demand`, loaded the reader from the file in 0.19 s and exited 0; the `.seen` and `.patches` SHA-256 values match the table below. [nemo-bf16-auto-lowram.log](nemo-bf16-auto-lowram.log)
- Page-lock note (#162): no `page-lock.txt` was left after the Qwen4 `auto`/`file` chats, the NemoChonk chat, or the multi-slot server test that reads pictures. [cargo-test.txt](cargo-test.txt) includes the new unit test.
- Server multi-slot path: `python3 tools/server_test.py --only-slots` against `serve --model ...Qwen4-35B-A3B-Unbound-IQ3_XXS-00001-of-00002.gguf --eyes ...Qwen4-35B-A3B-mmproj-BF16.gguf --slots 4 --card 12 --reserve 3`: **ALL CHECKS PASSED** (10 checks, including pictures in several chats at once and chats that outgrow the card). [server-slots.txt](server-slots.txt), [server-slots-serve.log](server-slots-serve.log)
- Not rerun on 0.7.1: full `server_test.py` (single-slot checks), `same`, Windows, RDNA 2 and RDNA 4. Gemma 4's picture reader was compile- and unit-tested only: no Gemma 4 model or picture reader file exists on this PC. The earlier 0.6.6 logs remain in the [0.6.6 evidence](../2026-12-29-eyes-066/README.md).

## Picture-reader alone: memory and time

Image: `docs/img/page-chat.png`. Command: `/usr/bin/time -v pyroclast see docs/img/page-chat.png --eyes MMPROJ --eyes-memory MODE --out PREFIX`. Each run reads the picture twice (the second time without warm-up) and writes `.patches` and `.seen`. All outputs were compared by SHA-256. The Q8_0 reader file is the local `/tmp/eyebench066/nemo-mmproj-q8_0.gguf` used in the earlier measurements.

| Reader | Mode | Max RSS | Load | Read 1 | Read 2 | Wall | Outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| NemoChonk BF16, 3,375,478,752 B | `ram` | 3.57 GiB (3,739,012 KiB) | 8.09 s | 1,612 ms | 1,563 ms | 0:12.04 | match |
| NemoChonk BF16 | `file` | 0.58 GiB (606,664 KiB) | 0.35 s | 6,623 ms | 1,609 ms | 0:08.99 | match |
| NemoChonk BF16 | `auto` | 3.57 GiB (3,738,912 KiB) | 7.97 s | 1,606 ms | 1,559 ms | 0:11.84 | match |
| NemoChonk BF16 | `auto` low RAM | 0.59 GiB (617,432 KiB) | 0.19 s | 1,687 ms | 1,629 ms | 0:03.91 | match |
| NemoChonk Q8_0, 1.8 GB, made locally | `ram` | 2.09 GiB (2,194,860 KiB) | 7.14 s | 1,347 ms | 1,316 ms | 0:10.36 | match |
| NemoChonk Q8_0 | `file` | 0.54 GiB (565,656 KiB) | 0.17 s | 1,400 ms | 1,360 ms | 0:03.32 | match |
| NemoChonk Q8_0 | `auto` | 2.09 GiB (2,194,172 KiB) | 1.58 s | 1,356 ms | 1,328 ms | 0:04.80 | match |
| Qwen4 BF16, 902,822,592 B | `ram` | 1.26 GiB (1,315,796 KiB) | 2.32 s | 548 ms | 528 ms | 0:03.84 | match |
| Qwen4 BF16 | `file` | 0.48 GiB (505,712 KiB) | 0.25 s | 1,668 ms | 535 ms | 0:02.82 | match |
| Qwen4 BF16 | `auto` | 1.26 GiB (1,316,160 KiB) | 2.29 s | 559 ms | 534 ms | 0:03.84 | match |

- `auto` selected RAM on this 64 GB machine in all three cases, with the same memory and read times as `ram`.
- The first streamed `file` read of each reader is slower here because its file was not in the page cache; the second (warm) read is close to RAM mode. Wall times are one run each, not a speed claim.
- Output SHA-256 (same in all modes and identical to the 0.6.8 outputs): NemoChonk BF16 `.seen` `1854a0be94a057c6b432f2b35c35580dfc01ea8cc7848e652cc65bf263f22bd6`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; NemoChonk Q8_0 `.seen` `ac78b2b9d6bfed4f3899b5f2b4546188b23e74e22224d9d48c112c684ffe8820`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; Qwen4 BF16 `.seen` `db6d1b16fc23c02af736c3b04d9497f0b6631e2f7d0bb3439fb7e6fd43073c43`, `.patches` `6da8b68ac8a3338640c0d9db2ac052f4af2cab7e40dfc8ce50f61413095b3c42`.

## Log files

- `binary.sha256`, `build.txt`, `cargo-test.txt`, `eyes-test.txt`: 0.7.1 binary hash, build, unit tests and eyes-test logs.
- `nemo-bf16-ram.log`, `nemo-bf16-file.log`, `nemo-bf16-auto.log`, `nemo-bf16-auto-lowram.log`: NemoChonk BF16 `see` runs above.
- `nemo-q8_0-ram.log`, `nemo-q8_0-file.log`, `nemo-q8_0-auto.log`: NemoChonk Q8_0 `see` runs above.
- `qwen-bf16-ram.log`, `qwen-bf16-file.log`, `qwen-bf16-auto.log`: Qwen4 BF16 `see` runs above.
- `qwen-engine-auto-noguess.log`, `qwen-engine-file-noguess.log`: Qwen4 engine `chat` runs with `--guess 0 --temp 0 --n 8`; both generated `The user wants a single-word description of`.
- `nemo-engine-auto.log`: NemoChonk engine `chat` run with a picture in `auto` mode; generated `[THINK]I'll respond with one word describing`.
- `server-slots.txt`, `server-slots-serve.log`: `tools/server_test.py --only-slots` output and server startup log on 0.7.1.
