# Qwen4 35B-A3B DFlash2 DDTree Theoretical Upper Bound

Zero-GPU-kernel-change counterfactual probe measuring the exact theoretical ceiling of conditional DDTree on Qwen4 35B-A3B DFlash2 across the 70-turn Spec-Bench suite (`--per-task 10 --max-tokens 512 --temperature 0 --seed 1 --reasoning-effort none`).

## Methodology

- Machine: `i12400` (Intel i5-12400 6c/12t AVX2, 30 GiB RAM, AMD Radeon RX 7900 XTX `gfx1100` 24 GiB VRAM, ROCm 10.2)
- Model: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`--table disk --reserve 2 --draft ~/Strata-data/dflash2-hf --adaptive on`)
- Isolated temporary build `~/Pyroclast-ddtree-probe` (removed after measurement; zero production repo files or HIP kernels modified).
- Env-gated `PYROCLAST_DDTREE_PROBE` forced `draft_n = max_most` (always 5 depths when `room >= 5`) and exported exact top-16 candidate IDs (`cand[5][16]`), `root_lp[16]`, and full parent-conditioned `cond_lp[4][16][16]` log-probabilities from the host codebooks and DFlash2 `unary`/`gate` tensors, plus target ground-truth suffix `truth[..5]` per decode step.
- Latency models used in offline evaluation:
  - **Measured concave MoE cost** (`q4-v64k-on`): `n=1..6` exact `[7.45, 8.72, 9.47, 10.12, 10.73, 11.31] ms`; `n=7..16` optimistically extrapolated via NNLS concave fit `a + b*(n-1) + c*sqrt(n-1)` (`a=7.4495, b=0.3662, c=0.9078`, giving `11.87..16.46 ms` assuming **zero** register spills, **zero** VRAM expert eviction, **zero** selector `cond_lp` D2H/CPU cost, and **zero** GDN/PLE/QSA tree kernel overhead).
  - **Draft cost**: `1.13 ms` (64K vocab), `1.55 ms` (248K vocab).
  - **Hypothetical flat dense cost**: `7.45 + 0.15 * (n - 1) ms` (counterfactual comparison showing how MoE verify slope suppresses tree gain).

## Trace Integrity & Sanity Checks

| Trace | Full-5 `dflash` steps | `copy` steps | Truncated (`len<5`) | `capture_probe` mismatch | Offline chain vs recorded `accepted` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **64K vocab** (default) | 4864 | 136 | 95 | **0** | **3527 / 3527** (bad=0) |
| **248K vocab** (full) | 4787 | 99 | 84 | **0** | **2978 / 2978** (bad=0) |

Both Spec-Bench runs completed `70/70` turns (`0` failed).

## Candidate-Pool Recall & Oracle Ceiling (`depth <= 5`)

### Depth-0 Rank Distribution

| Rank | 64K vocab | 248K vocab |
| --- | ---: | ---: |
| `0` | 3312 (68.1%) | 3315 (69.3%) |
| `1` | 529 (10.9%) | 538 (11.2%) |
| `2` | 198 (4.1%) | 211 (4.4%) |
| `3..15` | 417 (8.6%) | 435 (9.1%) |
| `miss` | 408 (8.4%) | 288 (6.0%) |

### First Linear-Chain Mismatch Rank Distribution

| Rank | 64K vocab (`n=4194`) | 248K vocab (`n=4009`) |
| --- | ---: | ---: |
| `1` | 1339 (31.9%) | 1366 (34.1%) |
| `2` | 522 (12.4%) | 562 (14.0%) |
| `3..15` | 990 (23.6%) | 1020 (25.4%) |
| `miss` | 1343 (32.0%) | 1061 (26.5%) |

### Infinite-Budget Top-16 Oracle

| Metric | 64K vocab | 248K vocab |
| --- | ---: | ---: |
| Linear chain (`B=5`) `E[1+A]` | 2.746 | 2.832 |
| Top-16 Oracle (`B=inf`, depth<=5) `E[1+A]` | **4.086** (+1.340, **+48.8%**) | **4.257** (+1.426, **+50.3%**) |

## Offline DDTree Simulation (Zero Tree Overhead Ceiling)

### Apples-to-Apples vs Adaptive Linear Chain (`B <= 5`, MoE Cost)

`w=0.69` applies temperature calibration `log_softmax(0.69 * lp)` before building/pruning. Comparing `DDTree w=0.69` directly against `AdLin w=0.69` separates true **branching gain** from **calibration gain**:

| Vocab | `w` | `AdLin B<=5` (`E[1+A]` / `E[n]` / `ms` / `tok/s`) | `DDTree B<=5` (`E[1+A]` / `E[n]` / `ms` / `tok/s`) | **Δ vs AdLin** | `DDTree B<=15` (`E[1+A]` / `E[n]` / `ms` / `tok/s`) | **Δ vs AdLin** |
| --- | ---: | --- | --- | ---: | --- | ---: |
| **64K** | `1.0` | `2.701 / 3.38 / 11.39 / 237.2` | `2.839 / 3.99 / 11.78 / 241.1` | **+1.63%** | `2.963 / 4.83 / 12.23 / 242.3` | **+2.15%** |
| **64K** | `0.69` | `2.622 / 2.66 / 10.89 / 240.8` | `2.780 / 3.37 / 11.35 / 244.9` | **+1.69%** | `2.876 / 3.90 / 11.64 / 247.1` | **+2.63%** |
| **248K** | `1.0` | `2.780 / 3.43 / 11.84 / 234.7` | `2.929 / 4.07 / 12.25 / 239.1` | **+1.86%** | `3.081 / 4.99 / 12.74 / 241.7` | **+2.99%** |
| **248K** | `0.69` | `2.699 / 2.74 / 11.37 / 237.4` | `2.874 / 3.48 / 11.85 / 242.6` | **+2.19%** | `2.992 / 4.11 / 12.18 / 245.6` | **+3.47%** |

### Fixed-Budget & 2-Branch Minimal Trees (MoE Cost, `w=1.0`)

| Strategy | 64K `E[1+A]` / `E[n]` / `tok/s` (vs AdLin) | 248K `E[1+A]` / `E[n]` / `tok/s` (vs AdLin) |
| --- | --- | --- |
| Linear fixed `B=5` | `2.746 / 5.00 / 220.7 (-6.9%)` | `2.832 / 5.00 / 220.2 (-6.2%)` |
| 2-branch always (`spine4 + d0r1`) | `2.717 / 5.00 / 218.4 (-7.9%)` | `2.781 / 5.00 / 216.3 (-7.9%)` |
| 2-branch gated (`p0<0.8, r1>0.1`, best of sweep) | `2.820 / 5.00 / 226.7 (-4.4%)` | `2.898 / 5.00 / 225.3 (-4.0%)` |
| DDTree fixed `free B=5` | `2.922 / 5.00 / 234.9 (-1.0%)` | `3.008 / 5.00 / 233.9 (-0.3%)` |
| DDTree fixed `free B=7` | `3.092 / 7.00 / 228.3 (-3.8%)` | `3.188 / 7.00 / 228.3 (-2.8%)` |
| DDTree fixed `free B=11` | `3.295 / 11.00 / 211.0 (-11.1%)` | `3.412 / 11.00 / 212.8 (-9.4%)` |
| DDTree fixed `free B=15` | `3.396 / 15.00 / 193.1 (-18.6%)` | `3.531 / 15.00 / 196.1 (-16.5%)` |

`chain_seed=false` (`free`) strictly beat `chain_seed=true` (`seed`) across every budget and `w` tested.

### Why Flat Dense Models Benefit Far More (Counterfactual Cost Model)

Under a hypothetical flat dense-like verify cost (`7.45 + 0.15 * (n - 1) ms`), the exact same 64K / 248K traces yield large DDTree gains:

| Config (`w=1.0`, `free`) | 64K `E[1+A]` / `E[n]` / `tok/s` (vs AdLin) | 248K `E[1+A]` / `E[n]` / `tok/s` (vs AdLin) |
| --- | --- | --- |
| Linear adaptive `B<=5` | `2.745 / 4.48 / 296.7 (+0.0%)` | `2.831 / 4.49 / 292.6 (+0.0%)` |
| DDTree adaptive `B<=5` | `2.922 / 5.00 / 313.2 (+5.6%)` | `3.008 / 5.00 / 308.5 (+5.4%)` |
| DDTree adaptive `B<=7` | `3.089 / 6.84 / 321.5 (+8.4%)` | `3.184 / 6.85 / 317.6 (+8.5%)` |
| DDTree adaptive `B<=11` | `3.261 / 9.79 / 324.5 (+9.4%)` | `3.384 / 9.90 / 322.8 (+10.3%)` |
| DDTree adaptive `B<=15` | `3.317 / 11.00 / 324.2 (+9.3%)` | `3.451 / 11.28 / 322.8 (+10.3%)` |

### Per-Task Breakdown (64K vocab, MoE Cost, `w=1.0`, `free`, zero tree overhead)

| Task | `N` | `AdLin` (tok/s) | `DT<=5` (tok/s) | Δ | `DT<=15` (tok/s) | Δ | Oracle `E[1+A]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mt_bench` | 2317 | 229.3 | 233.7 | +1.9% | 234.1 | +2.1% | 3.96 |
| `translation` | 300 | 188.4 | 190.7 | +1.2% | 194.9 | +3.5% | 3.35 |
| `summarization` | 662 | 230.7 | 235.7 | +2.2% | 237.0 | +2.8% | 4.26 |
| `qa` | 543 | 204.7 | 211.8 | +3.4% | 214.3 | +4.7% | 3.83 |
| `math_reasoning` | 413 | 306.5 | 306.6 | +0.0% | 310.3 | +1.2% | 4.63 |
| `rag` | 629 | 276.3 | 280.1 | +1.4% | 281.2 | +1.8% | 4.60 |

## Verdict: **NO-GO** for Qwen4 35B-A3B DDTree

1. **Zero-overhead ceiling is only `+1.6%..+1.7%` at `VT=6` (`B<=5`) and `+2.2%..+2.6%` even at hypothetical `VT=16` (`B<=15`)** on the default 64K vocab (`+1.9%..+2.2%` / `+3.0%..+3.5%` on 248K). Dinkelbach itself only expands `E[n] = 3.90..4.83` nodes on average even when given budget `15`.
2. **Every fixed-budget or simple 2-branch tree loses throughput** (`-0.3%` to `-18.6%` vs `AdLin`).
3. **Real implementation overhead exceeds the ceiling**: exporting `cond_lp[4][16][16]`, D2H/CPU tree construction, and rewriting 30-layer GDN/conv1d, PLE n-gram lookup, and 10-layer QSA (F16/Int8/NVFP4/Q4 + spill) kernels to tree topology while preserving `check`/`same` bit-exactness and `0` VGPR spills would wipe out a `~1.6%` theoretical ceiling (`~0.18 ms/pass`).
4. **Why the gap vs dense models is so large**: DFlash2's candidate pool itself holds `+48.8%` more tokens (Top-16 Oracle `4.086` vs `2.746`), and under a flat dense verify curve DDTree achieves **`+5.6%..+10.3%`**. The bottleneck on Qwen4 is the **MoE per-node verify cost** (`+0.50..+1.27 ms/node`), not draft-tree recall.
5. **Actionable takeaway**: Qwen4 optimization budget is far better spent on **target verify cost** (where ~90% of each `11.25 ms` pass lives) and keeping `AcceptanceEstimator` well-calibrated (note `w=0.69` alone lifted `AdLin` from `237.2 -> 240.8 tok/s`, `+1.5%`, by trimming low-confidence tail drafts).

## Infrastructure Note

During the first server launch on `i12400`, kernel logs reported a single BTRFS checksum warning on `/dev/nvme0n1p3` (`corrupt 47`, `ino 987630`, `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, offset `22422163456`). A subsequent direct `dd` read over that offset and both full Spec-Bench runs exited cleanly with `0` new kernel errors.
