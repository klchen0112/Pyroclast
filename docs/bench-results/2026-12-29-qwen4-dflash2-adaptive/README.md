# Qwen4 35B-A3B DFlash2 Adaptive Length A/B Spec-Bench

- Machine: `i12400` (Intel i5-12400 6c/12t AVX2, 30 GiB RAM, AMD Radeon RX 7900 XTX `gfx1100` 24 GiB VRAM, ROCm 10.2)
- Model: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`--table disk --reserve 2 --draft ~/Strata-data/dflash2-hf`)
- Dataset: [`tools/data/spec_bench/question.jsonl`](../../../tools/data/spec_bench/question.jsonl) (`--per-task 10`, 60 questions / 70 turns)
- Settings: `max_tokens=512`, `temperature=0.0`, `seed=1`, `reasoning_effort=none`
- Build: Pyroclast `0.6.24` (`dflash2` branch + `src/adaptive.rs`, `gfx1100`, zero HIP kernel changes)
- Both runs: `8595/10240 experts in VRAM`, `max_ctx=753664`, `0` failed turns
- Exact output SHA-256 match (`dflash2-on` vs `dflash2-off`): **23/70** turns (greedy tie-break drift across pass widths, same as 2026-12-27 Spec-Bench)

## Final A/B Results (`--adaptive off` vs `--adaptive on`)

| Task | `--adaptive off` (tok/s) | `--adaptive on` (tok/s) | Delta | `tok/pass` (off → on) | `draft/pass` (off → on) | `accept` (off → on) | `ms/pass` (off → on) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **mt_bench** | 205.2 | **210.7** | **+2.7%** | 2.36 → **2.47** | 1.99 → 2.21 | 68.3% → 66.6% | 11.47 → 11.70 |
| **translation** | 240.5 | **251.1** | **+4.4%** | 2.93 → **3.05** | 2.80 → 3.00 | 69.0% → 68.5% | 11.66 → 11.62 |
| **summarization** | 215.2 | **230.3** | **+7.0%** | 2.43 → **2.56** | 2.06 → 2.36 | 69.6% → 66.0% | 11.24 → 11.05 |
| **qa** | 203.7 | **209.8** | **+3.0%** | 2.15 → **2.27** | 1.73 → 2.01 | 66.5% → 63.0% | 10.49 → 10.72 |
| **math_reasoning** | 325.4 | **330.9** | **+1.7%** | 4.27 → **4.46** | 3.85 → 4.15 | 84.9% → 83.2% | 13.01 → 13.36 |
| **rag** | 259.3 | 255.1 | -1.6% | 2.99 → **3.01** | 2.60 → 2.88 | 76.5% → 69.7% | 11.47 → 11.73 |
| **overall** | 220.3 | **227.9** | **+3.4%** | 2.52 → **2.66** | 2.15 → 2.42 | 71.0% → 68.3% | 11.39 → 11.59 |

Raw JSON outputs: [`dflash2-off.json`](dflash2-off.json), [`dflash2-on.json`](dflash2-on.json).

## Live Controller Telemetry (`PYROCLAST_ADAPTIVE_DEBUG=1`)

Sample state at end of Spec-Bench (`n = 4938` observations):

```text
w=0.61 b=[+0.05 -0.30 -0.58 -0.32 -0.22] (n=4938) cap=5/5 pass=[5.58 6.98 8.39 9.79 11.19 12.59] draft=[1.55 1.57 1.55 1.79 1.86]
```

## Iteration Summary

| Iteration | Overall `off` → `on` (tok/s) | Delta | Cause / Fix |
| --- | ---: | ---: | --- |
| v1 | 225.8 → 213.9 | -5.3% | `pass_ms` timing boundary excluded SSD PLE reads for `n >= 2` while including them for `n = 1`, collapsing slope; sunk-cost `k*=0` override discarded paid drafts; missing per-turn `reset_sequence()`. |
| v2 | 221.1 → 222.7 | +0.7% | Fixed timing boundaries, removed sunk-cost `k*=0`, added per-turn reset, added Bayesian slope prior. Telemetry showed `w` oscillating `0.15..0.88` on extreme `logit(q)` spikes and raw per-width EMA creating flat plateaus in `est_pass_ms`. |
| **v3 (final)** | **220.3 → 227.9** | **+3.4%** | Clamped `logit` to `±5.5`, slowed decay (`0.995`), increased damping (`hw+25`, `hb+10`), lowered `REG` to `0.005`, clamped per-step updates (`±0.08`/`±0.15`), and switched `est_pass_ms` to the regularized affine fit `a + b*(n-1)`. |

## Verification Checks (`i12400`)

- `dflash-test --draft ~/Strata-data/dflash2-hf`: PASS (`catch_up(3)=0.13 ms, forward(B=6)=0.96 ms, select=0.06 ms`)
- `check --model qwen4-4bit --table disk --reserve 2 --draft ~/Strata-data/dflash2-hf --at 60 --n 12`: PASS (bit-identical for pass widths 2..=6)
- `same --model qwen4-4bit --table disk --reserve 2 --draft ~/Strata-data/dflash2-hf --at 900 --n 150 --adaptive on`: PASS (150/150 identical at temps 0, 0.7, 1.0)
