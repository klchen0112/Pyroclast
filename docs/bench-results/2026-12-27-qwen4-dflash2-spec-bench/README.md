# Qwen4 35B-A3B Spec-Bench: DMTP vs DFlash2 vs MTP vs No-Draft

- Machine: `i12400` (Intel i5-12400 6c/12t AVX2, 30 GiB RAM, AMD Radeon RX 7900 XTX `gfx1100` 24 GiB VRAM, ROCm 10.2)
- Model: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`--table disk --reserve 2`)
- Dataset: [`tools/data/spec_bench/question.jsonl`](../../../tools/data/spec_bench/question.jsonl) (`--per-task 10`)
- Settings: `max_tokens=512`, `temperature=0.0`, `seed=1`, `reasoning_effort=none`
- `none`: 8746/10240 experts in VRAM, `max_ctx=770048`, Pyroclast `0.6.1`
- `mtp`: 8445/10240 experts in VRAM, `max_ctx=765952`, Pyroclast `0.6.1`
- `dflash2`: 8595/10240 experts in VRAM, `max_ctx=753664`, Pyroclast `0.6.1`
- `dmtp`: 8221/10240 experts in VRAM, `max_ctx=729088`, Pyroclast `0.6.1`

- Exact output SHA-256 match (`mtp` vs `none`): **22/70** turns
- Exact output SHA-256 match (`dflash2` vs `none`): **18/70** turns
- Exact output SHA-256 match (`dmtp` vs `none`): **15/70** turns

| Task | Turns | Tokens | None (tok/s) | MTP (tok/s / speedup / tok/pass / acc) | DFlash2 (tok/s / speedup / tok/pass / acc) | DMTP (tok/s / speedup / tok/pass / acc) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **mt_bench** | 20 | 6904 | 144.0 | 220.0 / 1.53x / 2.27 / 68.6% | 215.1 / 1.49x / 2.48 / 71.4% | 201.7 / 1.40x / 2.33 / 69.4% |
| **translation** | 10 | 225 | 134.8 | 252.5 / 1.87x / 2.43 / 72.1% | 251.3 / 1.86x / 3.00 / 70.1% | 229.2 / 1.70x / 2.65 / 77.3% |
| **summarization** | 10 | 2092 | 142.2 | 232.8 / 1.64x / 2.15 / 67.7% | 233.1 / 1.64x / 2.53 / 71.6% | 215.0 / 1.51x / 2.29 / 68.2% |
| **qa** | 10 | 1253 | 139.9 | 222.7 / 1.59x / 2.10 / 67.1% | 206.3 / 1.47x / 2.18 / 65.5% | 191.7 / 1.37x / 2.03 / 65.3% |
| **math_reasoning** | 10 | 1141 | 138.2 | 272.9 / 1.97x / 2.90 / 83.6% | 325.6 / 2.36x / 4.27 / 84.9% | 267.9 / 1.94x / 3.40 / 82.4% |
| **rag** | 10 | 1824 | 142.6 | 252.2 / 1.77x / 2.43 / 74.2% | 255.5 / 1.79x / 2.92 / 75.2% | 240.0 / 1.68x / 2.70 / 74.3% |
| **overall** | 70 | 13439 | 142.5 | 230.5 / 1.62x / 2.30 / 70.5% | 229.0 / 1.61x / 2.61 / 72.7% | 212.2 / 1.49x / 2.41 / 70.8% |

Run full 480-question suite with: `python3 tools/spec_bench.py --base http://127.0.0.1:18083 --per-task 0 --max-tokens 512 --temperature 0 --reasoning-effort none --label <mode> --out <out.json>`
