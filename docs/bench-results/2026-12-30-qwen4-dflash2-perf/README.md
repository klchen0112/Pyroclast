# Qwen4 35B-A3B DFlash2 Performance Optimization (`dflash2` branch)

- Machine: `i12400` (Intel i5-12400 6c/12t AVX2, 30 GiB RAM, AMD Radeon RX 7900 XTX `gfx1100` 24 GiB VRAM, ROCm 10.2)
- Model: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`--table disk --reserve 2 --draft ~/Strata-data/dflash2-hf`)
- Dataset: [`tools/data/spec_bench/question.jsonl`](../../../tools/data/spec_bench/question.jsonl) (`--per-task 10`, 60 questions / 70 turns)
- Settings: `max_tokens=512`, `temperature=0.0`, `seed=1`, `reasoning_effort=none`
- Build: Pyroclast `0.6.24` (`dflash2` branch + 2026-12-30 optimizations, `gfx1100`)
- Baseline comparison: [`2026-12-29-qwen4-dflash2-adaptive`](../2026-12-29-qwen4-dflash2-adaptive/README.md) (`--adaptive off`: **220.3 tok/s**, `--adaptive on (v3)`: **227.9 tok/s**, `8595/10240` experts in VRAM, `max_ctx=753664`)
- New default (`q4-v64k-on`): `8649/10240` experts in VRAM (+54), `max_ctx=757760`, draft weights VRAM `2.58 -> 2.47 GiB`, `0` failed turns
- Exact output SHA-256 match (greedy tie-break drift across pass widths): `18/70` (`q4-v64k-on` vs `q4-v64k-off`), `20/70` (`q4-v64k-on` vs old `on`), `20/70` (`q4-v64k-on` vs old `off`), `23/70` (old `on` vs old `off`)

## Changes Evaluated

1. **Wave32 zero-barrier `df_attn`** ([`kernels/qwen4_dflash.cpp`](../../../kernels/qwen4_dflash.cpp)): `DF_SPLIT = 16` (was `8`), zero `barrier()`, zero LDS, GQA-8 shared KV reads, vectorized `f16x4`/`f32x4` loads (`33` VGPRs, `0` spill).
2. **Q4_0 draft MLP/O weights + `f16x2` / `fdot2`** ([`kernels/qwen4_dflash.cpp`](../../../kernels/qwen4_dflash.cpp), [`src/qwen4/dflash.rs`](../../../src/qwen4/dflash.rs)): block-32 Q4_0 for `o`, `gate_up`, `down` (~210M params, opt back to Q8_0 via `PYROCLAST_DFLASH_Q8=1`), packed `u32 xr[T][16]` activations with magic `0x64006400` (`-1032.0h`) nibble unpack and `__builtin_amdgcn_fdot2` FP32 accumulation (`df_mul_q4_6144_t6`: `116` VGPRs, `df_mul_q4_2048_t6`: `216` VGPRs, `0` spill). `fc`, `conv_proj`, `qkv`/`kv`, `sel_proj` remain Q8_0.
3. **Draft LM head vocabulary cap** ([`src/qwen4/dflash.rs`](../../../src/qwen4/dflash.rs), [`src/qwen4/graph.rs`](../../../src/qwen4/graph.rs), [`kernels/qwen4_dflash.cpp`](../../../kernels/qwen4_dflash.cpp)): `DEFAULT_DRAFT_VOCAB = 65536` (configurable via `PYROCLAST_DFLASH_VOCAB`, clamped `32768..=VOCAB`, `& !3`).
4. **Adaptive controller v4** ([`src/adaptive.rs`](../../../src/adaptive.rs), [`src/engine.rs`](../../../src/engine.rs)): regularized concave pass-cost fit `a + b*(n-1) + c*sqrt(n-1)` (`b, c >= 0`) when `>= 3` widths seen, global Dinkelbach objective `(1 + sum_{j<k} S_j) - rho * est_pass_ms(1 + k)` with EMA throughput `rho`, and Lookup copy arbitration for `r >= 0.55`.

## Ablation Results (`overall`, 70 turns, 0 failed)

| Run | Decode (tok/s) | Median (tok/s) | `tok/pass` | `draft/pass` | `accept` | `ms/pass` | `gen_tokens` | `prompt_n` | VRAM experts | Draft `d=1..5` (ms) | `rho` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `old-off` (2026-12-29) | 220.3 | 235.3 | 2.52 | 2.15 | 71.0% | 11.39 | 13393 | 16980 | 8595/10240 | — | — |
| `old-on` (2026-12-29, v3) | 227.9 | 232.3 | 2.66 | 2.42 | 68.3% | 11.59 | 13463 | 16981 | 8595/10240 | `1.55 1.57 1.55 1.79 1.86` | — |
| [`q8-v248k-on`](q8-v248k-on.json) | 231.9 | 246.8 | 2.75 | 2.83 | 61.8% | 11.78 | 13850 | 16979 | 8595/10240 | `1.38 1.40 1.41 1.49 1.62` | 0.307 |
| [`q4-v248k-belt4`](q4-v248k-belt4.json) | 231.6 | 247.4 | 2.69 | 2.65 | 63.9% | 11.57 | 13201 | 16981 | 8649/10240 | `1.37 1.29 1.38 1.46 1.59` | 0.264 |
| [`q4-v248k-on`](q4-v248k-on.json) | 233.9 | 247.6 | 2.73 | 2.73 | 63.5% | 11.62 | 13588 | 16979 | 8649/10240 | `1.28 1.28 1.31 1.41 1.55` | 0.305 |
| [`q4-v128k-on`](q4-v128k-on.json) | 235.9 | 246.3 | 2.66 | 2.73 | 60.8% | 11.20 | 13645 | 16984 | 8649/10240 | `1.06 1.10 1.10 1.17 1.28` | 0.269 |
| [`q4-v64k-off`](q4-v64k-off.json) | 233.7 | 239.0 | 2.45 | 2.08 | 70.0% | 10.44 | 13318 | 17496 | 8649/10240 | — | — |
| **[`q4-v64k-on`](q4-v64k-on.json) (default)** | **238.8** | **247.6** | **2.70** | **2.92** | **58.3%** | **11.25** | 13292 | 17497 | **8649/10240** | **`0.93 0.94 0.97 1.04 1.13`** | 0.227 |
| [`q4-v32k-on`](q4-v32k-on.json) | 212.9 | 226.2 | 2.08 | 1.46 | 73.8% | 9.72 | 13613 | 16985 | 8649/10240 | `0.88 0.82 0.94 0.97 1.05` | — |

Component attribution vs `old-on` (227.9 tok/s):
- `df_attn` + Dinkelbach + concave fit + Lookup arbitration (`q8-v248k-on`): **+4.0 tok/s** (`227.9 -> 231.9`)
- Q4_0 draft weights + `f16x2`/`fdot2` (`q4-v248k-on`): **+2.0 tok/s** (`231.9 -> 233.9`, +54 VRAM experts, `accept` rose `61.8% -> 63.5%`)
- Draft vocab cap `248K -> 64K` (`q4-v64k-on`): **+4.9 tok/s** (`233.9 -> 238.8`)
- Total vs `old-on`: **+10.9 tok/s (+4.8%)**; vs `old-off`: **+18.5 tok/s (+8.4%)**; median **232.3 -> 247.6 tok/s**
- `--belt 4` (`231.6` vs `233.9 tok/s`) did not help on `i12400` because `84.5%` of experts already fit in VRAM.
- `vocab=32K` (`212.9 tok/s`) dropped sharply because naive truncation starves real target tokens.

## Per-Task Breakdown (`old-off` / `old-on` / `q4-v64k-off` / `q4-v64k-on`)

| Task | `old-off` | `old-on` | `q4-v64k-off` | **`q4-v64k-on`** | vs `old-on` | vs `old-off` | `tok/pass` (`old-on` → new) | `draft/pass` (`old-on` → new) | `accept` (`old-on` → new) | `ms/pass` (`old-on` → new) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **mt_bench** | 205.2 | 210.7 | 219.0 | **223.3** | +6.0% | +8.8% | 2.47 → 2.57 | 2.21 → 2.74 | 66.6% → 57.2% | 11.70 → 11.46 |
| **translation** | 240.5 | 251.1 | 254.7 | **265.3** | +5.7% | +10.3% | 3.05 → 2.91 | 3.00 → 3.56 | 68.5% → 53.6% | 11.62 → 10.47 |
| **summarization** | 215.2 | 230.3 | 234.9 | **241.0** | +4.6% | +12.0% | 2.56 → 2.61 | 2.36 → 2.97 | 66.0% → 54.2% | 11.05 → 10.77 |
| **qa** | 203.7 | 209.8 | 213.6 | **210.5** | +0.3% | +3.3% | 2.27 → 2.25 | 2.01 → 2.67 | 63.0% → 46.9% | 10.72 → 10.62 |
| **math_reasoning** | 325.4 | 330.9 | 342.4 | **346.0** | +4.5% | +6.3% | 4.46 → 4.30 | 4.15 → 4.10 | 83.2% → 80.6% | 13.36 → 12.33 |
| **rag** | 259.3 | 255.1 | 260.6 | **269.8** | +5.8% | +4.1% | 3.01 → 3.02 | 2.88 → 3.20 | 69.7% → 63.2% | 11.73 → 11.14 |
| **overall** | 220.3 | 227.9 | 233.7 | **238.8** | **+4.8%** | **+8.4%** | 2.66 → 2.70 | 2.42 → 2.92 | 68.3% → 58.3% | 11.59 → 11.25 |

`rag`, which regressed `-1.6%` (`259.3 -> 255.1`) in the 2026-12-29 run, is now **+5.8%** over `old-on` (**+4.1%** over `old-off`).

## Live Controller Telemetry (`PYROCLAST_ADAPTIVE_DEBUG=1`, `q4-v64k-on`)

```text
w=0.69 b=[-0.25 -0.40 -0.59 -0.49 -0.56] (n=4500)
pass=[7.45 8.72 9.47 10.12 10.73 11.31]
draft=[0.93 0.94 0.97 1.04 1.13]
```

Marginal verification cost per added token is sharply sublinear (`+1.27, +0.75, +0.65, +0.61, +0.58 ms`), which the old affine fit (`+1.40 ms` flat) overestimated.

Note: In `q4-v64k-off` and `q4-v64k-on`, `prompt_n` rose by `~516` tokens (`16981 -> 17497`) because turn `81-t2` had `prompt_n=539` instead of `27` (turn 1 length `512` not reused as cached prefix).

## Verification (`i12400`, `gfx1100`, ROCm 10.2)

- `cargo test --release -- --skip opens_a_bitmap`: **235 passed; 0 failed; 14 ignored; 1 filtered out** (`opens_a_bitmap` skipped because `ffmpeg` is not installed on `i12400`).
- `llvm-readelf --notes qwen4d-gfx1100.co`: **`.vgpr_spill_count: 0` across all kernels** (`df_attn`: `33` VGPR, `df_mul_q4_6144_t6`: `116` VGPR, `df_mul_q4_2048_t6`: `216` VGPR).
- `dflash-test --draft ~/Strata-data/dflash2-hf`:
  - Q4 default: **PASS** (`f32_xn=4.70e-2/18.88 (rel=2.49e-3), xn=8.00e-2/29.22 (rel=2.74e-3), gate=1.11e-1/54.70 (rel=2.02e-3), prob=8.80e-4, catch_up(3)=0.13 ms, forward(B=6)=0.93 ms, select=0.06 ms`)
  - Q8 (`PYROCLAST_DFLASH_Q8=1`): **PASS** (`f32_xn=5.04e-2/16.86 (rel=2.99e-3), xn=8.52e-2/22.55 (rel=3.78e-3), gate=8.16e-2/55.00 (rel=1.48e-3), prob=7.86e-4, catch_up(3)=0.13 ms, forward(B=6)=0.97 ms, select=0.06 ms`)
- `profile`: draft weights VRAM **`2.58 -> 2.47 GiB`**, VRAM experts **`8595 -> 8649` (+54)**, `max_ctx` **`753664 -> 757760`**, `dflash2, block forward` at `pos=2048` **`1565.6 -> 904.6 us` (-42.2%, 1.73x)**.
- `check --at 60 --n 12`: **PASS** (bit-identical widths `2..=6`, same best token `12/12`, drawing identical).
- `same --at 900 --n 150 --adaptive on`: **PASS** (temp `0`: `150/150` identical, `238` vs `127` tok/s; temp `0.7`: `150/150`, `144` vs `123`; temp `1.0`: `150/150`, `164` vs `128`).
