# NemoChonk MXFP4 optimizations on Pyroclast 0.6.3

> By [NickyADuck](https://github.com/NickyADuck), for #132. Pyroclast 0.6.5 has the first change below, the attention kernels. The other two were slower on another PC: [why](../v0.6.5/README.md#nemochonk-what-was-taken-from-132).

Measured on 28 December 2026. One Pyroclast engine ran at a time. No commits or pushes were made for this validation before the PR branch.

## Setup

- Hardware: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3, 275 W cap), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4 3600 MT/s, Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic.
- Tree: upstream `origin/main` `4342abb` (Pyroclast 0.6.3), with the NemoChonk changes in this PR.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf` and draft `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`.
- The benchmark text is the 1,783,728-byte `long-text.txt` from the 2026-12-28 combined validation (three copies of five Rust source files; 573,724 tokens). It is not copied here to keep the tree small.

## Changes

1. **Attention kernels** (`kernels/attend.h`, `src/nemochonk/graph.rs`):
   - `soft_short` (32 threads, one wave) for rows of at most 256 keys; each block of 32 keys is summed in the same order as the 256-thread kernel. `graph.rs` selects `a_soft_short`/`c_soft_short` for short rows and keeps `a_soft`/`c_soft` otherwise.
   - The shared `val`/`c_val` kernels now use four groups per chunk, each taking four of the 16 heads. This lowers register use while keeping each head's key sum order. Normal `a_val`/`c_val` launches use four times as many groups; the format variants (`a_val_s`, `val` in `Less`) keep their old counts.
   - Launches are updated for decode, chats, draft step, prompt attention, tests and profile. `chats-test` adds a short-key mix that covers `c_soft_short` and four-group `c_val`.
2. **Shared CPU expert columns** (`src/nemochonk/experts.rs`, `any.rs`, `avx2.rs`, `avx512.rs`, `iq.rs`):
   - MXFP4 second-matrix reads now build the list of nonzero columns once per token (`columns`, `Columns::build`), then reuse it for all six pieces (`second_all` / `layer2_cols`). Before, every piece rebuilt the list.
   - `avx2.rs` and `avx512.rs` share `columns`/`layer2_cols`; `shared_columns_match_each_piece` checks bit equality against the per-piece path.
3. **Restore prompt-read speed** (`kernels/nemochonk.cpp`):
   - Upstream 0.6.3 enables `FEW_ROWS` to skip empty groups of 16 tokens in expert gemms. With this PC and long prompts it was 7-9% slower than 0.6.3 with `FEW_ROWS false`, while decode kept the 0.6.3 gain. This tree sets `FEW_ROWS false`. The comment points to this folder.

## Results

`bench --model <NemoChonk> --draft <mtp> --ctx 524288 --reserve 4 --text <long-text.txt> --pp N --tg 128|256 --rounds 1 --temp 0 --seed 1`.

| Build | 131K read | 131K write | 262K read | 262K write |
|---|---:|---:|---:|---:|
| 0.6.3 clean (`4342abb`) | 32.518 s (4031 tok/s) | 176.1 tok/s | 68.083 s (3850 tok/s) | 249.3 tok/s |
| 0.6.3, `FEW_ROWS false` only | 29.485 s (4445 tok/s) | 176.0 tok/s | — | — |
| **0.6.3 with this PR** | **29.728 s (4409 tok/s)** | **179.6 tok/s** | **63.101 s (4154 tok/s)** | **249.4 tok/s** |

One run each, not a median. Against clean 0.6.3, read speed is 9.4% higher at 131K (4409 vs 4031 tok/s) and 7.9% higher at 262K (4154 vs 3850 tok/s); write speed is 2.0% higher at 131K (179.6 vs 176.1 tok/s) and the same at 262K (249.4 vs 249.3 tok/s). The table shows that `FEW_ROWS false` alone accounts for almost all of the 131K read gain (29.485 s vs 29.728 s).

## Checks

Raw logs are in this folder as `.txt` files (test logs are named `tests-*.txt`).

- `cargo test --release --offline` (full unit test suite), including `shared_columns_match_each_piece`: 240 passed, 0 failed, 14 ignored; see `cargo-test.txt`.
- `tiles-test`, `chats-test` (including the short-key mix) and `attn-test 2600 64`: pass (`tests-tiles.txt`, `tests-chats.txt`, `tests-attn.txt`).
- `spill-test` (`tests-spill.txt`): PASS for NemoChonk, all four Qwen4 formats and Muse. In the NemoChonk test, the changed four-head `a_val` output matches the unchanged 16-head `a_val_s` streamed kernel byte for byte.
- NemoChonk `check --ctx 16384 --reserve 4 --park 0 --at 1,60 --n 4` (`check-short.txt`): same best token 4/4, bit-identical tokens per pass, mean KL 0.000243 at position 1 (worst 0.000963) and 0.000827 at position 60 (worst 0.001847). This exercises the short-key `a_soft_short` path.
- `PYROCLAST_SUMS=1 same --at 5000 --n 60 --guesses 0,0,3` (`same-5000.txt`): exit 0; control and guessed text 60/60 identical at temperatures 0, 0.7 and 1; all 14,848 experts matched the file bytes (4,689 in VRAM, 507 of 512 draft-head experts in VRAM).
- Changed kernels have 0 VGPR/SGPR spills in `nemochonk-gfx1100.co` (`a_soft`, `a_soft_short`, `a_val`, `c_soft`, `c_soft_short`, `c_val`, `p_expert*`; total 276 kernels, 17 baseline kernels with spills).

## Not tested

- Only gfx1100 (RX 7900 XTX) was run. RDNA 2/4 and Windows were not tested.
- The AVX-512 CPU path (`avx512.rs`) was not run: the test CPU is AVX2 only. The shared-column code in `avx512.rs` mirrors `avx2.rs`, but only the AVX2 path ran.
- The short-row switch at 256/257 keys was not tested at the exact boundary: the short chats mix uses 254 keys, and `check` uses positions 1 and 60.
- The `FEW_ROWS false` change was measured on this one machine only; other CPU and GPU combinations may respond differently.
- No Qwen4 or DeepSeek files were run. Only the MXFP4 NemoChonk file was tested; NemoChonk i-quant/mixed files exercise the shared-column code through the unit test only.
- The server test was not run for this PR.
