# NemoChonk AVX2 cold-expert kernels: baseline, optimization, evidence

Date: 2026-12-30. Development worktree: `Pyroclast-nemochonk-071` (branch `nemochonk-mx4c-q8-071`). PR branch: `nemochonk-avx2-071`, based on `origin/main` `26b56d0` (v0.7.1).
Only `src/nemochonk/avx2.rs` changed in production code for this task; its ignored benchmark and the test-only changes in `src/nemochonk/experts.rs` are covered by `changes.diff`. The development worktree also held unrelated uncommitted 0.6.5 GPU port edits; the AVX2 code under test is identical to the PR branch. Clean PR branch results are in `pr-branch/`.

## Machine and builds

- CPU: AMD Ryzen 7 3700X, 8 cores / 16 threads, AVX2 + FMA + F16C, no AVX-512. L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB.
- GPU: AMD Radeon RX 7900 XTX (gfx1100, 24 GiB), ROCm compatibility layer `/tmp/rocm-compat`.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 CARGO_TARGET_DIR=/tmp/target-071 cargo build --release --offline`.
- Baseline binary: `/tmp/pyroclast-071-port`, sha256 `212ab75a46cb2acf592af851cd97003ff4035859f7a32de13535dca91a0e8b92` (prior port build; CPU AVX2 kernels unchanged from baseline).
- Baseline test binary: `/tmp/pyroclast-071-avx2-baseline-testbin`, sha256 in `baseline-testbin.sha256`.
- Optimized binary used for the final A/B, pool, check and same runs: sha256 `a63b021e5624eb36ddac69a6af82872bd172fa3678913cf4e1a52a25c091e45e` (`avx2opt-binary.sha256`).
- Optimized binary after the audit pass (comments and tests only): `/tmp/pyroclast-071-avx2opt`, sha256 `cd9402f0b2b43698ff6401877a74a0a4763e0f496b68e349c4c08ed45cb0cbee` (`avx2opt-binary-after-audit.sha256`); it reran the bit-identical logits check and the server test.
- Optimized test binary: `/tmp/pyroclast-071-avx2-opt-testbin`, sha256 in `opt-testbin.sha256`.
- Raw perf check (`perf_event_paranoid=4`): `perf-check.txt`; hardware performance counters could not be used, so the breakdown uses the isolated benchmark kernel.
- Reproducible benchmark: `nemochonk::avx2::cold_bench::cold_profile` (`#[ignore]`), run with:
  `pyroclast-<testbin> nemochonk::avx2::cold_bench::cold_profile --ignored --nocapture`.
  It allocates 64 expert slots (`64 × 3,342,336 B = 214 MB`, larger than 32 MB L3), packs synthetic weights in the NemoChonk layout with realistic scales, and times each kernel over the cold slots. `AVX2=true` printed on this PC.

## Clean PR branch verification

Branch `nemochonk-avx2-071` was created from `origin/main` (`26b56d0`, v0.7.1) with only the two-file patch. Logs are in `pr-branch/`:

- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 CARGO_TARGET_DIR=/tmp/target-071 cargo build --release --offline` in `/tmp/pyroclast-avx2-pr`; exit 0, binary sha256 `5dce0174376eaefa69bdd887f4260068dcb66c87a2157e968f1ef9d7b40ab9a1`, version `pyroclast 0.7.1`.
- `cargo test --release --offline`: **322 passed, 0 failed, 26 ignored**, including `nemochonk::avx2::mx4_scale_edges`, `mx4_matches_both_nibbles`, `second_layer_by_columns`, and the extended `both_kinds_of_kernels_agree` (returns early on this AVX-512-less CPU).
- `logits --draft off --swaps 0 --prefill-cpu-cost 1 --ctx 524288 --reserve 4 --ids ids4096.txt --from 4032`: decode and prefill outputs byte-identical to the upstream baseline (`c5f6771a...` / `9dc740c1...`).
- `check --at 5000 --n 12 --park 0`: exit 0, same best token 12/12, mean KL 0.000027, worst 0.000161, tokens per pass 2..8 bit-identical.
- `same --at 900,5000 --n 200 --park 0`: exit 0, 200/200 control and guessed identical in all six runs (temperatures 0, 0.7, 1).

## Baseline: where the time goes

Log: `baseline-cold-profile.log` (single baseline run; use the fair A/B in `final-ab/` for before/after).

1. **Layer 1 (`gemv<24>`) is compute/decode-bound, not RAM-bound.**
   - Cold 1 thread: 254.4 µs min / 280.6 µs median (6.57 GB/s for 1,671,168 B).
   - L3-hot: 246.7 µs; L2-hot 128-row equivalent: 244.3 µs. Making the data cache-hot barely lowers the time.
   - `act` (squared ReLU, 4096 floats, warm): 2.8 µs. Whole layer 1: 256.9 µs.
2. **Layer 2 (`layer2`) has a fixed cost plus per-column decode cost; scale/block setup is large.**
   - All 6 pieces, 1 thread cold: all-zero **3.5 µs** (of which the zero-column scan replica is **3.4 µs**). So zeroing the 16 KiB list and scanning zero columns is nearly all the fixed cost.
   - 1/6 active columns (683 columns, 128 blocks, 360,576 B): **50.1 µs** (7.19 GB/s, 12.2 ns/column).
   - 1/3: 86.6 µs; 1/2: 125.5 µs; all 4096 columns: **228.3 µs** (7.32 GB/s, 9.3 ns/column).
   - Same-expert hot vs cold: 1/6 48.2 vs 50.1 µs; all 224.7 vs 228.3 µs. Layer 2 is also mostly decode/compute-bound.
   - 128 columns spread over 4 blocks: 10.9 µs; over 128 blocks: 26.1 µs. Same columns, 2.4× the time, so per-block scale/accumulator work is significant.
3. **Multi-token layer 1 has odd-token and one-token overheads.**
   - Baseline `gemm` with 1 thread cold: t=1 338.2 µs; t=2 364.6; t=3 **589.3**; t=4 532.0; t=5 **768.8**; t=6 682.6; t=7 **899.9**; t=8 829.9; t=16 1429.6; t=32 2587.0 µs.
   - Odd counts 3/5/7 are much slower than 4/6/8 because the old path fell back to a one-token kernel for the last token.
   - t=1 went through the 3-row decode buffer even though only one token exists.
   - Layer 2 contributes ~47–50 µs per token at 1/6 sparsity; `act` ~2.8 µs per token. Full expert at t=32: 4283.0 µs, 3.08 GB/s.
4. **8-thread cold pool (sparse 1/6 layer 2):**
   - 1 expert: layer1 42.2, layer2 15.3, total 57.9 µs/expert (35.1 GB/s total, 39.6 GB/s layer1; 2.03 MB of active data per expert).
   - 3 experts: 41.7 + 15.1 = 56.7 µs/expert; 8 experts: 39.0 + 13.4 = 52.3 µs/expert.
5. **All MXFP4-kind `any::tests::speed` type 39 baseline:** layer1 334 µs / layer2 109 µs per expert (`baseline-any-speed.log`; the test prints layer1 and layer2 times). Other expert formats (types 2..23) use `any.rs` kernels and are not touched.

## Changes tried and kept

All production changes are in `src/nemochonk/avx2.rs` (`changes.diff`):

1. **`codes` LUT and `half` scale representation.** Store the actual code values (`0,±0.5,±1,±1.5,±2,±3,±4,±6`) in the byte LUT and remove the `* 0.5` multiply in `half`. This matches the AVX-512 representation and removes one multiply per scale group by using exact power-of-two equivalence (`2c × (s/2) == c × s`). `mx4_matches_both_nibbles` was updated to the actual values. Fingerprints and model logits are unchanged.
2. **`layer2` zero-fill removal.** Replace `[0i32; I + 16]` with `MaybeUninit<i32>` and build a slice of the written prefix. This removes the 16 KiB stack memset per piece. Original block order and prefetching stay unchanged. Fixed all-zero cost dropped from 3.4–3.5 µs to 2.4 µs.
3. **`gemm` one-token and odd-token paths.**
   - Add `gemm1` (called only for `x.len() == 1`): decode each row and multiply directly with eight running sums per row, with the same summation order as `dots::<_, 1>`, so no 3-row L1 buffer is written.
   - For multi-token `gemm`, keep one call site of `dots::<3, 2>` / `dots::<1, 2>` and duplicate the last token for odd counts > 1. This removes the slow one-token fallback for 3/5/7/… tokens. Adding a second inlined call site materialized worse code and was rejected.
   - Fingerprint `gemm1` (`f4df4291c9f371b4`) and token 0 of the 3-token call are asserted bit-identical.
4. **Rejected experiment:** a bank-first/j-outer `layer2` reorder was bit-identical but slower (cold 1/6 45→67 µs; all 209→278 µs); it was reverted. All other rejected logs are kept in this folder for transparency.

## Final fair A/B (`final-ab/`)

Alternating runs: baseline test binary, optimized test binary, baseline, optimized. Two runs each; values below are `run1 / run2` (µs, 1 thread, cold; min over 5 rounds of 64 experts). All fingerprints are identical between baseline and optimized logs:
`gemv b5c9896da785f789`, `layer2-1/6 0766d298db23e1a3`, `layer2-all d6e8dffcf1fc97b1`, `gemm3 a54f33faf3480ba4`, `expert3 907e04cb0e9c1b5d`.

| Kernel / case | Baseline run1 / run2 | Optimized run1 / run2 | Change (mean) |
|---|---:|---:|---:|
| layer1 `gemv<24>` | 252.9 / 237.6 | 232.9 / 232.3 | -5.2% |
| layer2 all-zero fixed | 3.5 / 3.3 | 2.4 / 2.4 | -29% |
| layer2 1/6 columns (683 cols, 128 blocks) | 50.2 / 48.0 | 44.5 / 44.5 | -9.4% |
| layer2 all columns | 227.5 / 222.3 | 208.7 / 210.3 | -6.8% |
| `gemm` t=1 | 348.2 / 327.6 | 253.1 / 251.7 | -25.3% |
| full expert t=1 | 418.4 / 408.9 | 317.7 / 317.2 | -23.3% |
| `gemm` t=3 | 594.0 / 590.4 | 529.1 / 533.0 | -10.5% |
| full expert t=3 | 775.1 / 770.5 | 691.3 / 708.2 | -9.5% |
| `gemm` t=5 | 758.8 / 756.3 | 710.2 / 727.0 | -6.2% |
| full expert t=5 | 1089.4 / 1088.0 | 936.9 / 942.2 | -13.7% |
| `gemm` t=7 | 895.8 / 894.9 | 845.1 / 845.6 | -5.6% |
| full expert t=7 | 1310.7 / 1304.5 | 1168.4 / 1180.5 | -10.2% |
| `gemm` t=32 | 2622.9 / 2700.9 | 2597.8 / 2597.8 | -2.4% |
| full expert t=32 | 4314.3 / 4344.9 | 4210.2 / 4206.3 | -2.8% |

Even token counts (2/4/6/8/16) are close to flat; the large gains are at t=1 and odd counts, plus the smaller layer2/LUT gains. Layer2 trace: 1/3 84.3→77.6 µs (-8.0%), 1/2 122.1→113.3 (-7.2%), 1/16 28.4→24.5 (-13.8%), 128c/4b 10.6→9.0 (-15%), 128c/128b 25.8→19.9 (-23%). Same-expert hot 1/6 46.4→41.9 µs; hot all 218.6→205.7 µs.

Pool benchmark (`.` = `cpu::tests::speed`, ONLY=NemoChonk, alternating baseline/optimized `pool-ab/`, 6 samples each; synthetic fixture with 1/6 sparse layer2, 8 threads):
- decode: 58.4 → 57.9 µs/expert (flat).
- 1 token: **59.7 → 53.2 µs/expert (-10.8%)**.
- 4 tokens: 118.2 → 113.8 (-3.7%); 8: 184.2 → 181.4 (-1.5%); 16: 338.4 → 340.4 (+0.6%, noise); 32: 636.0 → 640.2 (+0.7%, one 710.9 outlier; median 640→622).
Run-to-run CPU frequency noise is 5–8%; the pool 32-token test is flat because the fixture is memory-heavy and the even-token path was already using the paired kernel.

Full model `PYROCLAST_PACE=1` (NemoChonk model + draft, ctx 524288, reserve 4; `profile-old-pace.log`, `same-new.log`, `profile-old-simd-pace.log`, `profile-new-simd-pace.log`):

| Run (order) | Build | 1 token µs/expert | 32 tokens µs/expert |
|---|---:|---:|---:|
| old 1 (default AVX2) | baseline | 82.91 | 1069.36 |
| new 1 (default AVX2) | optimized | 87.11 | 1010.50 |
| old 2 (`--simd avx2`) | baseline | 78.00 | 906.11 |
| new 2 (`--simd avx2`) | optimized | 70.34 | 916.10 |
| mean | baseline | 80.46 | 987.74 |
| mean | optimized | 78.73 (-2.2%) | 963.30 (-2.5%) |

The 1-token value is memory-bandwidth-bound and varies by about ±10% between runs (the two pairs change sign); the 32-token value is also noisy (the two pairs are -5.5% and +1.1%). Mean differences are about -2%, so the full-model timing does not prove a speedup; the isolated cold-kernel and pool tests above show where the kernel gains are. `TIMED` stays (38.2, 133.0) because it is the Ryzen 9 9950X3D reference and that path uses AVX-512 kernels, which this change does not touch. The PC defaults to AVX2; `--simd avx2` produced the same AVX2 path as logged above.

`any::tests::speed` (single run, `optimized-any-speed.log` vs `baseline-any-speed.log`): type 39 (MXFP4) layer1/layer2 334/109 → 257/57 µs; other format types stay within run noise (e.g. type 12 411/81 vs 411/82), as expected because their kernels are untouched.

## Exactness and checks

- **Model logits, old vs new binary, bit-identical:** `logits --draft off --swaps 0 --prefill-cpu-cost 1 --ctx 524288 --reserve 4 --ids ids4096.txt --from 4032 --out /tmp/...` produces 64 rows × 262144 logits in prefill and decode. Both files compare with `cmp` byte-identical:
  - decode sha256 `c5f6771abb81d1e1ec6fc7021abf26e6065e0ce0b40b518d80b9a7ac01f0a545` (`logits-old.log` / `logits-new.log`)
  - prefill sha256 `9dc740c15ce7988450896a992bdc38be8e3538c93af82fca3d5420f78afb6d04`
  This directly exercises the changed AVX2 kernels in the real model with a fixed CPU/GPU split.
- `check --at 5000 --n 12 --park 0`: exit 0; mean KL 0.000001, worst 0.000009, same best token 12/12; identical to the last bit by tokens per pass 2..8: yes (`check-fixed.log`).
- `check --at 40000 --n 8 --park 0`: exit 0; mean KL 0.000000, worst 0.000000, same best token 8/8; identical to the last bit by tokens per pass 2..8: yes (`check-long.log`).
- `same --at 900,5000 --n 200 --park 0`: exit 0; control 200/200 and guessed 200/200 identical at temperatures 0, 0.7 and 1 for both prompts (`same-new.log`). The default prompt is built from source (`SAMPLE`), so cross-version text hashes are not used as a fixed-prompt comparison; the fixed-cost logits comparison above is the cross-build bit-exact test.
- `cargo test --release --offline`: **322 passed, 0 failed, 26 ignored** (`unit-tests-after-audit.log`; before the audit test additions, `unit-tests.log` had 321 passed). The audit pass fixed stale `codes`/`half` comments and added `nemochonk::avx2::mx4_scale_edges` (checks all 256 scale bytes and the old doubled-code/halved-scale equivalence), and extended `nemochonk::experts::tests::both_kinds_of_kernels_agree` to run `gemm` with 1..=5 tokens so the AVX-512 reference test covers `gemm1`, even pairs and duplicated-last-token odd counts. On this PC the AVX-512 comparison still returns early because the CPU has no AVX-512; `mx4_matches_both_nibbles`, `mx4_scale_edges` and `second_layer_by_columns` run here; the new logits run (after the audit binary) is byte-identical to the baseline output. `cold_profile` is the 26th ignored test.
- Server test (`server.log`, `server-test.log`): `serve --model MODEL --ctx 131072 --reserve 3 --port 8083,8082` with the optimized binary, then `python3 tools/server_test.py`: exit 0, 46 `ok`, 0 `FAILED`, `ALL CHECKS PASSED`; server stopped afterwards.
- Kernel tests with the new binary: `tiles-test` PASS, `spill-test` PASS, `kv-test` PASS, `any-test` PASS, `iq-test` PASS (logs in this folder).
- No new compiler warnings in production code; `build.log` and `build-after-audit.log` have the two pre-existing warnings (`Store::new` unused, `Plan::first` unused).

## Files in this folder

- `baseline-cold-profile.log`, `baseline-pool-speed.log`, `baseline-any-speed.log`: baseline measurements.
- `final-ab/`: two alternating baseline/optimized `cold_profile` runs used for the final table.
- `pool-ab/`: three alternating baseline/optimized `cpu::tests::speed` runs.
- `lut-profile.log`, `l2-profile.log`, `l2-mu-profile.log`, `odd-profile.log`, `pre-gemm-rework-profile.log`, `gemm-pair-profile.log`, `gemm1-profile.log`: intermediate checkpoints; `l2-profile.log` / `odd-profile.log` include rejected experiments (layer2 bank-first reorder and extra gemm call site) before revert.
- `optimized-pool-speed.log`: earlier full `cpu::tests::speed` run; `optimized-any-speed.log`: final any-format speed run.
- `unit-tests.log`, `build.log`, `*-test.log`, `check-*.log`, `same-new.log`, `logits-*.log`, `profile-old-pace.log`: final validation.
- `changes.diff`: diff of `src/nemochonk/avx2.rs` and the test change in `src/nemochonk/experts.rs` against HEAD for this task.
- `server.log`, `server-test.log`, `profile-old-simd-pace.log`, `profile-new-simd-pace.log`, `logits-new-after-audit.log`, `unit-tests-after-audit.log`, `build-after-audit.log`, `avx2opt-binary-after-audit.sha256`: audit-pass validation.
- `pr-branch/`: clean `origin/main` + this patch verification (build, unit tests, logits, check, same, binary sha256 `5dce0174...`). The logs show `same` text hashes for the source-derived sample prompt; the fixed-cost logits output is byte-identical to the upstream baseline.
