# Picture readers in RAM by default, file streaming when RAM is short on 0.6.6

29 December 2026. Branch on upstream `f23aa8b` (Pyroclast 0.6.6). This updates PR #147 after the owner's feedback: the NemoChonk and Qwen4/Flash picture readers stay in page-locked RAM by default, as in 0.6.5, and only read their weights from the GGUF file on demand when RAM is short. `--eyes-memory auto|ram|file` selects the policy; `auto` is the default and leaves 512 MiB free besides the reader's size. The earlier streamed-only branch remains available as the file mode. Muse Glimmer and DeepSeek still load their reader into RAM; their changes only return `Result` from picture reads.

The PR keeps the previous correctness work: picture errors return `Result` through engine preparation and `read` and reach the server as `Event::Failed`; a failed streamed read leaves the picture's patches intact so a retry is safe; all GPU events are freed on every return path; and the 0.6.6 Q8_0 NemoChonk reader works in both RAM and file modes.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time.

- Base 0.6.6 binary SHA-256: `b8241be67bbf9a90af170db20ddd773c48608129139d93c94136ca0b7e24c09e`.
- Earlier streamed-only branch binary SHA-256: `75a0963d90c8a1bcc17a6fe4fb60599fe43e6fd41b6a241ac8c8336e0c93c243`.
- Current branch binary SHA-256: `4b153d025afd4e5c31917f74b9b581d39923ba428575b7252f467b95d3d2ac9f`.

## Build and tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: **269 passed, 0 failed, 19 ignored**. [cargo-test.txt](cargo-test.txt)
- `pyroclast eyes-test`: **PASS**, products within 1.27e-5 of the mean size. [eyes-test.txt](eyes-test.txt)
- `pyroclast see ... --eyes-memory ram|file|auto` for NemoChonk BF16, NemoChonk Q8_0 and Qwen4 BF16: all exit 0; outputs are byte-identical across the three modes and match the earlier measurements ([logs](#log-files)).
- Engine path: `chat` on Qwen4 Unbound IQ3 with the Qwen4 BF16 picture reader and `docs/img/page-chat.png` exited 0 with both `--eyes-memory auto` (printed `picture reader in RAM (0.8 GiB)`) and `--eyes-memory file` (printed `picture reader (0.8 GiB) is read from the file on demand`); both generated the same 8 tokens. [qwen-engine-auto.log](qwen-engine-auto.log), [qwen-engine-file.log](qwen-engine-file.log)
- Engine path: `chat` on NemoChonk Nano 95B with the BF16 NemoChonk picture reader and `docs/img/page-chat.png`, `--eyes-memory auto`, printed `picture reader in RAM (3.1 GiB)` and exited 0. [nemo-engine-auto.log](nemo-engine-auto.log)
- The unit test `eyes_memory_fallback` checks that `auto` chooses RAM above the reader size plus 512 MiB, chooses file below that, and that `ram`/`file` override it.
- Low-RAM fallback: under `ulimit -v 7000000`, `pyroclast see ... --eyes-memory auto` failed to allocate the reader buffer, printed `RAM is short: not enough RAM for 3.1 GiB; reading the picture reader from the file on demand`, loaded the reader from the file in 0.17 s and exited 0; the `.seen` and `.patches` SHA-256 values match the table above. [nemo-bf16-auto-lowram.log](nemo-bf16-auto-lowram.log)
- The earlier `server_test.log` ends with the known Muse INT4 `context grows while writing` failure documented in `AGENTS.md`; the Muse reader still loads into RAM and is unchanged by this PR.

## Picture-reader alone: memory and time

Image: `docs/img/page-chat.png`. Command: `/usr/bin/time -v pyroclast see docs/img/page-chat.png --eyes MMPROJ --eyes-memory MODE --out PREFIX`. Each run reads the picture twice (the second time without warm-up) and writes `.patches` and `.seen`. All outputs were compared by SHA-256.

| Reader | Mode | Max RSS | Load | Read 1 | Read 2 | Wall | Outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| NemoChonk BF16, 3,375,478,752 B | `ram` | 3.57 GiB (3,738,804 KiB) | 8.28 s | 1,619 ms | 1,565 ms | 12.15 s | match |
| NemoChonk BF16 | `file` | 0.59 GiB (616,812 KiB) | 0.17 s | 1,699 ms | 1,612 ms | 3.89 s | match |
| NemoChonk BF16 | `auto` | 3.57 GiB (3,739,084 KiB) | 8.42 s | 1,607 ms | 1,571 ms | 12.38 s | match |
| NemoChonk Q8_0, 1.8 GB, made locally | `ram` | 2.09 GiB (2,194,556 KiB) | 1.74 s | 1,366 ms | 1,328 ms | 5.01 s | match |
| NemoChonk Q8_0 | `file` | 0.54 GiB (566,088 KiB) | 0.18 s | 1,411 ms | 1,361 ms | 3.35 s | match |
| NemoChonk Q8_0 | `auto` | 2.09 GiB (2,194,496 KiB) | 2.13 s | 1,345 ms | 1,333 ms | 5.40 s | match |
| Qwen4 BF16, 902,822,592 B | `ram` | 1.25 GiB (1,315,716 KiB) | 2.40 s | 575 ms | 532 ms | 3.97 s | match |
| Qwen4 BF16 | `file` | 0.48 GiB (505,820 KiB) | 0.13 s | 590 ms | 550 ms | 1.65 s | match |
| Qwen4 BF16 | `auto` | 1.25 GiB (1,315,968 KiB) | 2.34 s | 547 ms | 545 ms | 3.90 s | match |

- `auto` selected RAM on this 64 GB machine in all three cases, with the same memory and read times as `ram`.
- File mode saves 2.98 GiB with the BF16 NemoChonk reader, 1.55 GiB with the Q8_0 NemoChonk reader, and 0.77 GiB with the Qwen4 reader. It keeps the reader's weights out of RAM; the first picture after a start reads them from the GGUF file (and the cache), which is why the two warm read times are slightly slower than RAM mode. Wall times are one run each: file mode has a shorter total because it does not load the whole reader at start, and should not be read as a speed claim.
- Output SHA-256 (same in all modes and identical to the earlier measurements): NemoChonk BF16 `.seen` `1854a0be94a057c6b432f2b35c35580dfc01ea8cc7848e652cc65bf263f22bd6`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; NemoChonk Q8_0 `.seen` `ac78b2b9d6bfed4f3899b5f2b4546188b23e74e22224d9d48c112c684ffe8820`, `.patches` `570e8024b55670961bb71fb3fc9c6243eeb091956eaa2e37003a636d93500c10`; Qwen4 BF16 `.seen` `db6d1b16fc23c02af736c3b04d9497f0b6631e2f7d0bb3439fb7e6fd43073c43`, `.patches` `6da8b68ac8a3338640c0d9db2ac052f4af2cab7e40dfc8ce50f61413095b3c42`.

## Log files

- `build.txt`, `cargo-test.txt`, `eyes-test.txt`: final build and test logs.
- `nemo-bf16-ram.log`, `nemo-bf16-file.log`, `nemo-bf16-auto.log`: NemoChonk BF16 `see` runs above.
- `nemo-q8_0-ram.log`, `nemo-q8_0-file.log`, `nemo-q8_0-auto.log`: NemoChonk Q8_0 `see` runs above.
- `qwen-bf16-ram.log`, `qwen-bf16-file.log`, `qwen-bf16-auto.log`: Qwen4 BF16 `see` runs above.
- `qwen-engine-auto.log`, `qwen-engine-file.log`: Qwen4 engine `chat` runs with a picture in both modes.
- `nemo-engine-auto.log`: NemoChonk engine `chat` run with a picture in `auto` mode.
- `nemo-bf16-auto-lowram.log`: NemoChonk BF16 `see` in `auto` mode under `ulimit -v 7000000`, where the RAM allocation fails and the file path is used.
- `base-nemo.log`, `base-nemo-q8.log`, `base-qwen.log`, `eyes-nemo.log`, `eyes-nemo-q8.log`, `eyes-qwen.log`, `same5000.txt`, `server_test.log`: documentation from the earlier base and streamed-only branch runs, kept for comparison. The Muse INT4 checks are unchanged by this update because the Muse reader still loads into RAM.
