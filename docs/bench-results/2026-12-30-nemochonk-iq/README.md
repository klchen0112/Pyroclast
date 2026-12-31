# NemoChonk with i-quants on RDNA 3, 30 December 2026

CPU and GPU optimizations for `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (37.2 GiB, `-DIQ` / `nemochonki`) on RDNA 3 (`gfx1100`), based on `v0.7.1` (`26b56d0`). Weights keep their exact format and precision; nothing is rounded, dropped, or approximated.

Machine: AMD Radeon RX 7900 XTX (`gfx1100`, RDNA 3, 24 GiB, ~0.3 GiB held by OS), AMD Ryzen 5 7500X3D (6 cores / 12 threads, AVX-512), 64 GB DDR5 (~61 GiB visible), Arch Linux (`7.3.11-arch1-2`), ROCm `10.2.0`.

## Speed (`pyroclast-bench-v1`, ABBA order)

Ran in alternating order (`base_r4`, `opt_r4`, `opt_r15`, `base_r15`) with `--learn off`, `--rounds 3`, `--pause-seconds 0`, greedy sampling, 512-token cap. Medians across 3 rounds (`min-max` in `raw/results_*.json`). Each fresh server also ran one cold ~4K request before `tools/bench.py` warmup.

| Case | `v0.7.1` (`--reserve 4.0`) | This PR (`--reserve 4.0`) | Change | `v0.7.1` (`--reserve 1.5`) | This PR (`--reserve 1.5`) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold 4K (~4060 tok) read / write | 3921.5 / 82.9 | **4033.7 / 91.0** | +2.9% / +9.8% | 4061.7 / 99.1 | **4178.2 / 107.4** | +2.9% / +8.4% |
| Short (~45 tok) read / write | 182.9 / 150.0 | **252.3 / 169.3** | +37.9% / +12.9% | 212.8 / 160.6 | **266.2 / 179.1** | +25.1% / +11.5% |
| `prompt-4k` (~4096 tok) read / write | 4135.5 / 135.4 | **4282.3 / 145.4** | +3.5% / +7.4% | 4027.1 / 148.2 | **4250.3 / 168.9** | +5.5% / +14.0% |
| `prompt-16k` (~16360 tok) read / write | 4796.4 / 129.4 | **4979.8 / 142.9** | +3.8% / +10.4% | 4794.3 / 140.5 | **4976.6 / 151.9** | +3.8% / +8.1% |
| 3 concurrent requests (`--slots 3`, 3 x 256 tok) | 132.6 | **161.7** | +21.9% | 156.5 | **186.4** | +19.1% |

TTFT medians (`short` / `prompt-4k` / `prompt-16k`):
- `--reserve 4.0`: `0.27 -> 0.19 s` / `1.02 -> 1.00 s` / `3.45 -> 3.32 s`
- `--reserve 1.5`: `0.23 -> 0.18 s` / `1.04 -> 1.01 s` / `3.44 -> 3.31 s`

VRAM expert count: `6231 -> 6144` (`--reserve 4.0`), `7239 -> 7126` (`--reserve 1.5`) — pre-unpacked scale overhead for `col4` holds ~113 fewer experts in VRAM while still improving throughput in every case.

`tools/bench.py` sanity checks: `12/12` on all four runs.

## CPU timing (`PYROCLAST_PACE=1` and `ram_speed`)

- `PYROCLAST_PACE=1` (`bench --pp 4096 --tg 64 --rounds 1 --seed 1 --reserve 4.0`):
  - `v0.7.1`: `157.84 us` (1 token), `779.72 us` (32 tokens)
  - This PR: `133.11 us` (1 token, -15.7%), `880.90 us` (32 tokens)
- `ram_speed` (`3 at once, 128 rows`, `--ignored`):
  - `[21, 18]` (`IQ3_XXS` W2): `first 61, second 25, both 86 us`
  - `[21, 21]` (`IQ3_S` W2): `first 62, second 35, both 95 us`
  - `[21, 22]` (`IQ2_S` W2): `first 51, second 46, both 97 us`

## Kernel notes (`llvm-readelf --notes`)

Compiled with `PYROCLAST_CHIPS=gfx1100` (all kernels):
- `nemochonk` (MXFP4) and `nemochonka` (`-DANY`): all 277 pre-existing kernels keep identical `vgpr`, `sgpr`, `vgpr_spill`, `sgpr_spill`, and `lds` vs `v0.7.1` (`changed=0`).
- `nemochonki` / `nemochonkm`:
  - `d_ffn2_col4_t1..t8`: `0` VGPR spills, `0` SGPR spills, `lds=12288`.
  - `d_ffn2_t1..t8`: `sgpr 107 -> 34`, `sspill 18-19 -> 0`, `lds 37632-39424 -> 1664-2560`, `d_ffn2_t1` `vgpr 255 -> 136`, `d_ffn2_t3` `vgpr 255 -> 142`.
  - `p_gemm`, `p_gemm_act`: `vgpr 194 -> 186`, `0` spills; `p_expert1_wide`: `vgpr 198 -> 190`, `0` spills.
  - `p_expert2`, `p_expert2_wide`: `0` spills (`lds 45056` / `53248`).

## Verification

| Check | Result |
| --- | --- |
| `cargo test --release` | `321 passed; 0 failed; 25 ignored` |
| `iq-test`, `tiles-test`, `kv-test`, `spill-test`, `any-test` | all pass |
| `check --at 60,3000 --n 12 --reserve 1.5 --text <fixed>` | pos 60: `mean KL 0.000007, worst 0.000062, 12/12`, `2..8: yes`; pos 3000: `mean KL 0.000048, worst 0.000528, 12/12`, `2..8: yes`; indexer exact (`4.8e-6`); 21100-token checkpoint exact |
| `same --at 900,5000 --n 200 --reserve 1.5 --text <fixed>` | `200/200 identical` (control and guessed, temperatures `0`, `0.7`, `1`) |
| `tools/server_test.py` (`--port 8083,8082 --reserve 1.5 --learn off`) | `51/51` (`ALL CHECKS PASSED`) |

Not tested: Windows, RDNA 2, RDNA 4, non-`IQ3_S` NemoChonk files, AVX2-only CPUs (`--simd avx2`).

## Files

`raw/`: `environment.txt`, `co_compare.txt`, `cargo_test.txt`, `ram_speed.txt`, `iq-test.txt`, `tiles-test.txt`, `kv-test.txt`, `spill-test.txt`, `check.txt`, `same.txt`, `server_test.txt`, `cold4k_*.json`, `slots3_*.txt`, `results_*.json`, `pace_*.txt`.
