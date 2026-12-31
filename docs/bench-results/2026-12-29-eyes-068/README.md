# Picture readers in RAM by default, file streaming when RAM is short on 0.6.8

29 December 2026. Branch rebased onto upstream `b49d6d9` (Pyroclast 0.6.8). The earlier 0.6.6 evidence is kept in [2026-12-29-eyes-066](../2026-12-29-eyes-066/README.md). The behavior is the same: the NemoChonk and Qwen4/Flash picture readers stay in page-locked RAM by default, as in 0.6.5, and only read their weights from the GGUF file on demand when RAM is short. `--eyes-memory auto|ram|file` selects the policy; `auto` is the default and leaves 512 MiB free besides the reader's size. Muse Glimmer and DeepSeek still load their reader into RAM.

The rebase resolved conflicts in `src/main.rs` (0.6.8 `--threads`, `--progress` and usage text) and `src/server.rs` (0.6.8 progress overlay and multi-slot `Talk::new(..., x.progress)` with the `Result` error handling). `verify_faults` now propagates picture-preparation errors from `prepare` as well. Picture changes from the PR are unchanged.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time.

- Branch binary SHA-256: `3656bf53a5987b4334f3905053353f7c8f2fa4c91a3c2e6d423ebdad2f9e5f65`.

## Build and tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: **285 passed, 0 failed, 20 ignored**. [cargo-test.txt](cargo-test.txt)
- `pyroclast eyes-test`: **PASS**, products within 1.27e-5 of the mean size. [eyes-test.txt](eyes-test.txt)
- `pyroclast see ... --eyes-memory ram|file|auto` for NemoChonk BF16, NemoChonk Q8_0 and Qwen4 BF16: all exit 0; outputs are byte-identical across the three modes and match the 0.6.6 outputs ([logs](#log-files)).
- Engine path: Qwen4 Unbound IQ3 `chat` with the Qwen4 BF16 picture reader and `docs/img/page-chat.png` exited 0 with both `--eyes-memory auto` (RAM, 0.8 GiB) and `--eyes-memory file` (file on demand); both generated 8 tokens. With default guessing the generated text differed in this pair; with `--guess 0` both generated the same 8 tokens, byte for byte. [qwen-engine-auto.log](qwen-engine-auto.log), [qwen-engine-file.log](qwen-engine-file.log), [qwen-engine-auto-noguess.log](qwen-engine-auto-noguess.log), [qwen-engine-file-noguess.log](qwen-engine-file-noguess.log)
- Engine path: NemoChonk Nano 95B `chat` with the BF16 NemoChonk picture reader and `docs/img/page-chat.png`, `--eyes-memory auto`, printed `picture reader in RAM (3.1 GiB)` and exited 0. [nemo-engine-auto.log](nemo-engine-auto.log)
- The unit test `eyes_memory_fallback` checks that `auto` chooses RAM above the reader size plus 512 MiB, chooses file below that, and that `ram`/`file` override it.
- Low-RAM fallback: under `ulimit -v 7000000`, `pyroclast see ... --eyes-memory auto` failed to allocate the reader buffer, printed `RAM is short: not enough RAM for 3.1 GiB; reading the picture reader from the file on demand`, loaded the reader from the file in 0.19 s and exited 0; the `.seen` and `.patches` SHA-256 values match the table below. [nemo-bf16-auto-lowram.log](nemo-bf16-auto-lowram.log)
- Server multi-slot path: `python3 tools/server_test.py --only-slots` against `serve --model ...Qwen4-35B-A3B-Unbound-IQ3_XXS-00001-of-00002.gguf --eyes ...Qwen4-35B-A3B-mmproj-BF16.gguf --slots 4 --card 12 --reserve 3`: **ALL CHECKS PASSED** (10 checks, including pictures in several chats at once and chats that outgrow the card). [server-slots.txt](server-slots.txt), [server-slots-serve.log](server-slots-serve.log)
- Not rerun on 0.6.8: full `server_test.py` (single-slot checks), `same`, Windows, RDNA 2 and RDNA 4. The earlier 0.6.6 logs remain in the [0.6.6 evidence](../2026-12-29-eyes-066/README.md).

## Picture-reader alone: memory and time

Image: `docs/img/page-chat.png`. Command: `/usr/bin/time -v pyroclast see docs/img/page-chat.png --eyes MMPROJ --eyes-memory MODE --out PREFIX`. Each run reads the picture twice (the second time without warm-up) and writes `.patches` and `.seen`. All outputs were compared by SHA-256.

| Reader | Mode | Max RSS | Load | Read 1 | Read 2 | Wall | Outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| NemoChonk BF16, 3,375,478,752 B | `ram` | 3.56 GiB (3,733,144 KiB) | 8.54 s | 1,595 ms | 1,559 ms | 12.40 s | match |
| NemoChonk BF16 | `file` | 0.58 GiB (611,508 KiB) | 0.18 s | 1,677 ms | 1,608 ms | 3.88 s | match |
| NemoChonk BF16 | `auto` | 3.56 GiB (3,733,404 KiB) | 8.45 s | 1,589 ms | 1,551 ms | 12.32 s | match |
| NemoChonk Q8_0, 1.8 GB, made locally | `ram` | 2.09 GiB (2,188,732 KiB) | 1.95 s | 1,348 ms | 1,317 ms | 5.18 s | match |
| NemoChonk Q8_0 | `file` | 0.53 GiB (560,176 KiB) | 0.18 s | 1,392 ms | 1,340 ms | 3.31 s | match |
| NemoChonk Q8_0 | `auto` | 2.09 GiB (2,188,944 KiB) | 1.67 s | 1,357 ms | 1,323 ms | 4.91 s | match |
| Qwen4 BF16, 902,822,592 B | `ram` | 1.25 GiB (1,310,220 KiB) | 2.34 s | 555 ms | 525 ms | 3.88 s | match |
| Qwen4 BF16 | `file` | 0.48 GiB (500,564 KiB) | 0.12 s | 590 ms | 544 ms | 1.62 s | match |
| Qwen4 BF16 | `auto` | 1.25 GiB (1,310,456 KiB) | 2.49 s | 541 ms | 523 ms | 4.01 s | match |

- `auto` selected RAM on this 64 GB machine in all three cases, with the same memory and read times as `ram`.
- File mode saves 2.98 GiB with the BF16 NemoChonk reader, 1.56 GiB with the Q8_0 NemoChonk reader, and 0.77 GiB with the Qwen4 reader. It keeps the reader's weights out of RAM; the first picture after a start reads them from the GGUF file (and the cache), which is why the two warm read times are slightly slower than RAM mode. Wall times are one run each: file mode has a shorter total because it does not load the whole reader at start, and should not be read as a speed claim.
- Output SHA-256 (same in all modes and identical to the 0.6.6 outputs): NemoChonk BF16 `.seen` `1854a0be94a057c6b432f2b35c35580dfc01ea8cc7848e652cc65bf263f22bd6`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; NemoChonk Q8_0 `.seen` `ac78b2b9d6bfed4f3899b5f2b4546188b23e74e22224d9d48c112c684ffe8820`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; Qwen4 BF16 `.seen` `db6d1b16fc23c02af736c3b04d9497f0b6631e2f7d0bb3439fb7e6fd43073c43`, `.patches` `6da8b68ac8a3338640c0d9db2ac052f4af2cab7e40dfc8ce50f61413095b3c42`.

## Log files

- `build.txt`, `cargo-test.txt`, `eyes-test.txt`: 0.6.8 build and test logs.
- `nemo-bf16-ram.log`, `nemo-bf16-file.log`, `nemo-bf16-auto.log`: NemoChonk BF16 `see` runs above.
- `nemo-q8_0-ram.log`, `nemo-q8_0-file.log`, `nemo-q8_0-auto.log`: NemoChonk Q8_0 `see` runs above.
- `qwen-bf16-ram.log`, `qwen-bf16-file.log`, `qwen-bf16-auto.log`: Qwen4 BF16 `see` runs above.
- `qwen-engine-auto.log`, `qwen-engine-file.log`: Qwen4 engine `chat` runs with default guessing.
- `qwen-engine-auto-noguess.log`, `qwen-engine-file-noguess.log`: the same runs with `--guess 0`; both generated `The user wants a single-word description of`, SHA-256 `cd3684de3eff891dd592cfe3d6c1e85956d288e4fd960be7ed78b26973873b7a`.
- `nemo-engine-auto.log`: NemoChonk engine `chat` run with a picture in `auto` mode.
- `nemo-bf16-auto-lowram.log`: NemoChonk BF16 `see` in `auto` mode under `ulimit -v 7000000`, where the RAM allocation fails and the file path is used.
- `server-slots.txt`, `server-slots-serve.log`: `tools/server_test.py --only-slots` output and the server startup log on 0.6.8.
