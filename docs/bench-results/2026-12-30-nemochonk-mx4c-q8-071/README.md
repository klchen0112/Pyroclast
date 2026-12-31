# NemoChonk: MX4C staging split, MX4C unroll cap and Q8 weight streaming on 0.7.1 (2026-12-30)

Base: upstream `v0.7.1` (`26b56d0`). This updates and combines the NemoChonk lossless optimization work on the newest engine: the 8-row MX4C weight staging split from the 0.6.8 PR (#159), an MX4C WMMA unroll cap, and non-temporal Q8 weight loads for the single-pass `d_gemv_3072` kernels. Only `kernels/gemm.h`, `kernels/gemv.h` and `kernels/nemochonk.cpp` change; this new evidence folder is added.

## Change

- `kernels/gemm.h`, MX4C staging: one lane now handles 8 columns x 8 rows per step instead of 8 columns x 16 rows. The loop counts each 16-row block as two 8-row halves (`q < NN / 16 * (KS / 8) * 2`, `hw = q & 1`); each step loads one `u32` per column and unpacks `f16x8 e[8]`, then writes 4 rows at `at + hw * 4` and 4 at `+ 64`. The packed layout, tile layout and staged f16 values are unchanged.
- `kernels/gemm.h`, FEW WMMA branch: `#pragma clang loop unroll_count(FMT == MX4C ? 2 : KS / 16)` caps MX4C step unrolling at 2. Without the cap, the split staging loop still uses 256 VGPRs and spills; two steps keep the standard build spill-free. All other formats keep unroll `KS / 16`.
- `kernels/gemv.h`: `gemvt` takes a new `NTW = false` template flag. For `FMT == Q8`, weight loads use `__builtin_nontemporal_load(wp)` / `(wp + 1)` only when `NTW && T <= 6`; `x` and the block scale stay cached. `T = 7, 8` keep cached loads because those passes read weights twice.
- `kernels/nemochonk.cpp`: `DENSE_FEW_3072` uses `gemvt<Q8, ..., true>` for `d_gemv_3072` in the standard build and falls back to `DENSE_FEW` in `ANY` / `IQ` builds (no change for those builds).

## PC and build

- AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), 8-core CPU with AVX2; Ubuntu 26.04.1 LTS; 64 GB DDR4. One Pyroclast process at a time; other programs held 0.4-0.7 GiB of VRAM during the profile runs.
- Base binary `/tmp/pyroclast-071-base`: clean upstream `v0.7.1` `26b56d0`, SHA-256 `9939fc03af842724e2599527ba9596a9d08c2deb7213c5c86056e24c7407b407`.
- Opt binary `/tmp/pyroclast-071-opt`: `v0.7.1` plus the three-file change, SHA-256 `d2e58779991e18f287d7ab36a9a41c4e1db0af78ea453e9911e8ce5a79b5ebeb`.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline` in worktree `/home/nicky/Desktop/LocalAI/Pyroclast-nemochonk-071`; both builds exit 0 with the same two baseline warnings (`build-base.log`, `build-opt.log`).
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf`; draft: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`.
- Fixed text: `long-text.txt` (1,783,728 bytes, SHA-256 `f3a65652db4defa0a225751583ca1c7f39da6ab47fdddd953b75d00a2df7c053`); 4096-token ids: `ids4096.txt` (SHA-256 `ab0e221e86ab097a5105831127620c512fd2bbd45b260415ebf71b4d9bc4eae6`).

## Kernel microbenchmark (`any-test`)

Three alternating pairs, base then opt back to back. All 6 runs print `any-test: PASS`; the error/verification lines before the timing section are identical in every pair. Table entries are means of 3 runs; raw runs are in `any-test/summary.txt`.

| Kernel (us) | Base | Opt | Change |
|---|---:|---:|---:|
| Q8_0 output head | 964.6 (959.1-968.5) | 887.9 (884.7-889.7) | -7.9% |
| Q8_0 mixer, 1 token | 75.6 (75.6-75.7) | 66.2 (66.2-66.3) | -12.4% |
| Q8_0 mixer, 4 tokens | 78.5 (78.3-78.7) | 74.9 (74.7-75.2) | -4.6% |
| MXFP4 first matrix, 1 token | 23.4 (23.1-23.6) | 23.5 (23.2-23.9) | +0.6% |
| MXFP4 first matrix, 4 tokens | 73.6 (73.5-73.7) | 73.1 (72.8-73.4) | -0.8% |
| MXFP4 second matrix, 1 token | 15.6 (15.6-15.6) | 15.6 (15.5-15.7) | +0.2% |
| MXFP4 second matrix, 4 tokens | 41.5 (41.4-41.5) | 41.7 (41.5-42.0) | +0.6% |
| MXFP4 16 groups, first matrix | 109.3 (108.7-109.7) | 109.4 (109.0-110.1) | +0.1% |
| MXFP4 16 groups, second matrix | 284.4 (282.5-287.0) | 171.5 (171.4-171.7) | -39.7% |
| MXFP4 wide, first matrix | 179.6 (179.0-180.6) | 180.2 (180.0-180.6) | +0.3% |
| MXFP4 wide, second matrix | 345.3 (344.6-345.7) | 201.7 (200.4-202.9) | -41.6% |

The other format rows stay within about +/-3% of run-to-run variation (unchanged kernels). `probe` in the same three alternating pairs shows `d_gemv_3072_t1` 790.7 -> 840.0 GB/s (+6.2%) and `d_gemv_3072_t4` 765.7 -> 811.7 GB/s (+6.0%); see `probe/summary.txt`.

## Fixed-text benchmark

Runs were one process at a time in alternating order (`base-1`, `opt-1`, `opt-2`, `base-2`), with `--rounds 2`:

```
bench --model <model> --draft <draft> --ctx 524288 --reserve 4 \
  --text long-text.txt --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1
```

| Run | Build | 131K read | 256-token write | Tokens/pass | Log |
|---|---|---:|---:|---:|---|
| base-1, round 1 | Base `v0.7.1` | 32.528 s (4030 tok/s) | 179.3 tok/s | 2.52 | `bench-base-1.log` |
| base-1, round 2 | Base `v0.7.1` | 32.605 s (4020 tok/s) | 191.1 tok/s | 2.63 | `bench-base-1.log` |
| opt-1, round 1 | Opt | 29.246 s (4482 tok/s) | 182.0 tok/s | 2.60 | `bench-opt-1.log` |
| opt-1, round 2 | Opt | 29.225 s (4485 tok/s) | 195.1 tok/s | 2.68 | `bench-opt-1.log` |
| opt-2, round 1 | Opt | 29.188 s (4491 tok/s) | 180.4 tok/s | 2.55 | `bench-opt-2.log` |
| opt-2, round 2 | Opt | 29.169 s (4493 tok/s) | 196.1 tok/s | 2.71 | `bench-opt-2.log` |
| base-2, round 1 | Base `v0.7.1` | 32.525 s (4030 tok/s) | 182.1 tok/s | 2.58 | `bench-base-2.log` |
| base-2, round 2 | Base `v0.7.1` | 32.621 s (4018 tok/s) | 190.3 tok/s | 2.63 | `bench-base-2.log` |

Summary of all four read rounds per build:

| Build | Mean read | Range | Mean tok/s |
|---|---:|---:|---:|
| Base `v0.7.1` | 32.570 s | 32.525-32.621 s | 4024.5 |
| Opt | 29.207 s | 29.169-29.246 s | 4487.8 |

Mean read time is 10.32% lower and mean read throughput is 11.51% higher; every opt round is faster than every base round (29.169-29.246 s against 32.525-32.621 s). Write throughput has nearly the same mean (185.7 vs 188.4 tok/s) and varies with guesses per pass (2.55-2.71 opt against 2.52-2.63 base), so this is not a decode speedup or regression claim.

## Profile

Clean single runs in the same session (`profile-base.log`, `profile-opt.log`):

| Metric | Base | Opt | Change |
|---|---:|---:|---:|
| output head | 957.8 us, 893 GB/s | 878.9 us, 974 GB/s | -8.2% time |
| output head bandwidth | 882 GB/s | 963 GB/s | +9.2% |
| output head memory, 14 matrices | 791 GB/s | 906 GB/s | +14.5% |
| all GDP projections, one after another | 801 GB/s | 805 GB/s | +0.5% |
| prefill (profile) | 4617 tok/s | 5273 tok/s | +14.2% |

The profile's repeated-call `sum per token` (5.38 -> 6.67 ms) is **not** a regression claim: on repeated calls the base build reuses the 60 MB GDP matrix from L2 (GDP projection 23.6 us), while non-temporal weight loads bypass L2 (65.5 us). The cold output-head lines above and the fixed-text bench are the relevant measurements.

## Kernel resources (`resources.log`)

- Standard `p_expert2`: base `v0.7.1` source is unchanged from 0.6.8, where the same kernel had 256 VGPRs, 219 spills and 336 private bytes; the split alone had 223 spills, and this combined change has **247 VGPRs, 30 SGPRs, 0 VGPR spills, 0 private bytes**. The 0.6.8 baseline and split-only counts are in the [0.6.8 resource log](https://github.com/NickyADuck/Pyroclast/blob/nemochonk-mx4c-066/docs/bench-results/2026-12-29-nemochonk-mx4c-068/resources.log).
- Standard `p_expert2_wide`: base 256 VGPRs, 244 spills and 340 private bytes; split alone 211 spills; combined **246 VGPRs, 26 SGPRs, 0 spills, 0 private bytes**.
- `d_gemv_3072_t1..t8`: all 0 VGPR spills and 0 private bytes in the standard build. `t1` is 50 VGPRs, `t4` 170, `t6` 234, `t7`/`t8` 177. Disassembly shows `global_load_b128 ... slc dlc` for weight loads in `t1..t6`; `t7` and `t8` keep cached loads; `d_gemv_3072_act_t1` and the other GEMV kernels are unchanged.
- `ANY`/`IQ`/`M` variants: pre-existing spills in kernels not changed by this PR are unchanged (for example `ANY` `p_expert2` 17 spills, `ANY` wide 21, `IQ` `p_expert1` 9, `IQ` wide 35, `M` wide 82); all `d_gemv_3072` kernels in those variants have 0 spills.

## Tests and exactness

- Builds: base and opt exit 0 with the same two baseline warnings (`build-base.log`, `build-opt.log`).
- `logits --draft off --swaps 0 --prefill-cpu-cost 1 --ctx 524288 --reserve 4 --ids ids4096.txt --from 4032`: base and opt exit 0; outputs are byte-identical (`cmp` shows 0 differing bytes). Decode SHA-256 `c5f6771abb81d1e1ec6fc7021abf26e6065e0ce0b40b518d80b9a7ac01f0a545`; prefill SHA-256 `9dc740c15ce7988450896a992bdc38be8e3538c93af82fca3d5420f78afb6d04`; see `logits-base.log`, `logits-opt.log`, `logits-sha256.txt`.
- `check --text long-text.txt --at 5000 --n 12 --park 0`: exit 0 (`check-fixed-opt.log`): mean KL 0.000120, worst 0.000666, same best token 12/12; identical to the last bit for tokens per pass 2..8; indexer 2048 chosen of 5012 positions match a plain sort exactly; drawing checks same; broken-answer checks present.
- `same --at 900,5000 --n 200 --park 0`: exit 0 (`same.log`): all 6 runs (prompts 900 and 5000, temperatures 0, 0.7 and 1) control and guessed 200/200 identical.
- `cargo test --release --offline`: exit 0; 321 passed, 0 failed, 25 ignored (`cargo-test.log`).
- `tiles-test`, `spill-test` (NemoChonk, Qwen4 f16/nvfp4/q4_0/int8, Muse), `iq-test` (including NemoChonk), `kv-test`: all exit 0 and PASS (`tiles-test.log`, `spill-test.log`, `iq-test.log`, `kv-test.log`).
- `tools/server_test.py` against `serve --ctx 131072 --reserve 3 --port 8083,8082`: exit 0, 46 checks `ok`, 0 failed, `ALL CHECKS PASSED` (`server.log`, `server-test.log`).

Runtime checks above used the standard build; the `ANY`/`IQ`/`M` variants were checked at build and resource-extraction level only. Only gfx1100 (RX 7900 XTX) was run; Windows, RDNA 2 and RDNA 4 were not tested. The `Warning: Resource leak detected by SharedSignalPool` line at the end of GPU runs is also present in the upstream baseline.

## Log files

- `build-base.log`, `build-opt.log`: release builds (warnings).
- `any-test/summary.txt` and `any-test/base-0..2.log`, `any-test/opt-0..2.log`: alternating kernel microbenchmark logs.
- `probe/summary.txt` and `probe/base-0..2.log`, `probe/opt-0..2.log`: GEMV bandwidth probes.
- `bench-summary.txt`, `bench-base-1.log`, `bench-opt-1.log`, `bench-opt-2.log`, `bench-base-2.log`: fixed-text benchmark runs above.
- `profile-base.log`, `profile-opt.log`: clean profile runs.
- `resources.log`: spill/resource notes and disassembly load samples.
- `commands.txt`: exact commands, paths and binary hashes.
- `logits-base.log`, `logits-opt.log`, `logits-sha256.txt`, `check-fixed-opt.log`, `same.log`: exactness checks.
- `tiles-test.log`, `spill-test.log`, `iq-test.log`, `kv-test.log`, `cargo-test.log`, `server.log`, `server-test.log`: kernel, unit and server tests.
