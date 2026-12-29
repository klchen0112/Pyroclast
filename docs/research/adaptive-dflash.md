# Adaptive DFlash: Primary-Source Research & Comparison with Pyroclast

**Date:** 2026-12-29  
**Scope:** Primary-source survey of DFlash, DFlash 2, AdaFlash (often referred to as "Adaptive DFlash"), serving-engine Adaptive Verification (vLLM / SGLang / llama.cpp), closely related adaptive diffusion-tree drafters (DSpark, TreeSpark), and a direct comparison against Pyroclast's existing DFlash 2 implementation for Muse Glimmer 1.5 30B.

> **Verification note:** Because only web search summaries (not raw PDFs, HTML full text, or PR diffs) were accessible during this session, every claim below is traced to its primary source (arXiv ID, official GitHub repository/PR/issue, official blog, or local Pyroclast file). Specific equations, hyperparameters, hardware SKUs, and per-dataset table rows that could not be inspected verbatim are explicitly flagged as **unverified gaps** rather than estimated or interpolated.

> **Disambiguation check:** Searching `"Adaptive DFlash" -AdaFlash` returned exclusively AdaFlash / diffusion speculative decoding sources. No distinct, unrelated primary-source project or paper literally titled "Adaptive DFlash" was found.

---

## 1. Foundational DFlash & DFlash 2

### 1.1 DFlash — *Block Diffusion for Flash Speculative Decoding*
- **Primary sources:** Chen, Liang, & Liu (UC San Diego / Z-Lab), [arXiv:2602.06036](https://arxiv.org/abs/2602.06036); official repository `z-lab/dflash` (referenced via downstream docs/checkpoints and GitHub).
- **Core mechanism:** Replaces sequential autoregressive draft models (e.g., EAGLE-3) with a lightweight **block-diffusion transformer** that drafts an entire block of tokens in a single non-causal forward pass.
  - **Block structure:** Default `block_size = 16`: position `0` is the verified anchor token, and positions `1..15` are initialized as `MASK` tokens and denoised simultaneously in one parallel pass ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036); NeMo AutoModel DFlash docs citing `z-lab/dflash`).
  - **Draft architecture:** Default **5 transformer layers** (8 layers for Qwen3-Coder variants).
  - **Target hidden-state extraction & KV injection:** Hidden states are extracted online from **5 uniformly spaced target layers** (`target_layer_ids`), projected, and injected into the draft model's key/value attention context (KV injection) so the parallel drafter conditions directly on deep target semantics rather than an incremental autoregressive KV cache.
  - **Training objective:** Target weights (including `embed_tokens` and `lm_head`) remain frozen; only the draft stack, feature projections, and norms are trained. Supervision applies cross-entropy loss on masked positions `1..block_size-1`, weighted by an exponential **position/loss decay** factor `w_k = exp(-(k-1)/γ)` to prioritize accuracy on earlier positions where a single error truncates the entire accepted prefix.
- **Key reported results ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)):**
  - Lossless acceleration exceeding **6×** over standard autoregressive decoding (reported up to ~6.1× on Qwen3-8B) and up to **2.5×** faster than EAGLE-3 across standard benchmarks (including GSM8K, Math500, HumanEval, and MT-Bench).
- **Unverified gaps (not readable verbatim from search summaries):** Exact full results table (per-model/per-dataset acceptance length `τ` and speedup numbers across Qwen3-4B/8B/Coder and Llama-3.1-8B), exact value of decay constant `γ`, learning rate/optimizer/dataset mix, and exact hardware SKU/batch settings.

### 1.2 DFlash 2 — *Keep Drafting Parallel*
- **Primary sources:** Inco AI & Z-Lab, official blog post *"DFlash 2: Keep drafting parallel"* (August 18, 2026, `inco.ai/blog/dflash2`).
- **Bottleneck addressed:** Original DFlash predicts each masked slot independently in parallel. That causes two failure modes: (1) local coherence errors / "stutters" when neighboring positions disagree, and (2) **suffix decay**, where acceptance probability falls sharply toward the tail of the block.
- **Architectural upgrades (preserving single-pass parallel drafting):**
  1. **Grouped dynamic local convolutions:** Short causal 2-tap in-block dynamic convolutions wrapping the attention and MLP sublayers, enabling adjacent positions in the parallel block to exchange local state without sequential decoding steps. (Confirmed in Pyroclast's Muse Glimmer GGUF loader: `conv_kernel_size = 2`, `conv_group_size = 16`, [draft.rs](file:///home/klchen/open/Pyroclast/src/muse/draft.rs#L24).)
  2. **Low-rank candidate path selector:** Instead of taking an independent argmax per slot, the drafter retains a top-*k* shortlist per position (`k = 16` in Muse Glimmer's draft) and applies a lightweight low-rank (`rank = 256`) bilinear/pairwise scoring head using predecessor/successor token tables gated by draft hidden state. This traces a coherent sequence path through candidate tokens before target verification.
- **Published gains (`inco.ai/blog/dflash2`):**
  - **~21% more accepted tokens** per pass (roughly **16–25%** acceptance-length improvement over DFlash 1) while adding only **~1.3%** to draft–verify cycle latency.
  - End-to-end lossless throughput multipliers reported around **2.7×–3.4×** for **Qwen3.8-27B** and **3.1×–4.6×** for Meta's **Muse Glimmer** (exact task/concurrency breakdown not readable verbatim).
- **Unverified gaps:** Exact equations of the grouped convolution and selector training loss, exact per-benchmark tables from `inco.ai/blog/dflash2`, and whether Qwen3.8-27B vs Muse Glimmer share identical layer-tap ratios.

---

## 2. AdaFlash ("Adaptive DFlash")

- **Primary sources:**
  - Yu-Yang Qian, Hao-Cong Wu, Chen Chen, Jiacheng Sun, Zhenhua Dong, Peng Zhao, & Zhi-Hua Zhou (Nanjing University / LAMDA & Huawei Foundation Model Dept.), *"AdaFlash: Adaptive Speculative Decoding via On-Policy Distilled Diffusion Drafters"*, [arXiv:2607.19223](https://arxiv.org/abs/2607.19223) (COLMW'26 Spotlight).
  - Official repository: [`LAMDA-effML/AdaFlash`](https://github.com/LAMDA-effML/AdaFlash) (originally associated with `ZinYY/AdaFlash`).
  - Pretrained/released checkpoint noted in search results: `AdaFlash/Qwen3-8B-AdaFlash` (Hugging Face).

### 2.1 Diagnosis of Diffusion-Drafter Variance
Because DFlash-style diffusion drafters use **bidirectional attention** and **target KV injection** to denoise an entire block simultaneously, global dependency acts as a double-edged sword ([arXiv:2607.19223](https://arxiv.org/abs/2607.19223)):
1. **Domain-level variance:** Acceptance rates fluctuate heavily across tasks/domains (e.g., chat vs. code vs. math) when deployed out-of-distribution relative to offline pretraining data.
2. **Token-level (position-level) variance:** Acceptance probabilities vary heterogeneously across positions within the same draft block (decaying unevenly across easy vs. hard regions), so verifying a fixed full-length block wastes target-model compute on low-probability tail tokens—especially under high concurrency.

### 2.2 On-Policy Distillation (OPD) Algorithm
To eliminate domain-level variance and continuously adapt the drafter to the live deployment distribution ([arXiv:2607.19223](https://arxiv.org/abs/2607.19223); `alphaxiv.org` / `themoonlight.io` mirrors of arXiv:2607.19223):
- **Mixture OPD loss:** Combines a **hard-label cross-entropy** term on the target model's top-1 token (for stability and fast convergence) with a **clipped reverse-KL divergence** term (mode-seeking, concentrating probability mass on the target model's high-probability modes rather than mode-covering like forward-KL):
  $$\mathcal{L}_{\mathrm{OPD}} = \alpha \, \ell_{\mathrm{hard}} + (1 - \alpha) \, \ell_{\mathrm{clip}}^{\mathrm{rkl}}$$
- **Entry-wise divergence clipping:** Because diffusion drafters produce broad, high-entropy distributions over large vocabularies, outlier vocabulary entries can cause massive gradient spikes in reverse-KL. AdaFlash caps each individual `(position i, vocab entry y)` term at threshold $\delta > 0$ before summing:
  $$\ell_{\mathrm{clip}}^{\mathrm{rkl}} = \frac{1}{k} \sum_{i=1}^{k} \sum_{y \in \mathcal{V}} \min\!\left(\mathrm{KL}\!\left([q_w]_i \,\|\, [p_v]_i\right),\, \delta\right)$$
  *(Note: search summaries render the inner term as `KL([q_w]_i || [p_v]_i)` without showing the explicit per-token summand `q_w(y) log(q_w(y)/p_v(y))` verbatim—flagged below as a gap to double-check against the PDF.)*
- **Online/asynchronous training–inference loop:** Implemented on top of a customized **SGLang** runtime ([`LAMDA-effML/AdaFlash`](https://github.com/LAMDA-effML/AdaFlash)) that decouples target serving/rollout from drafter OPD updates using **hot-swappable draft checkpoints** and a scheduler smoothing coefficient $\beta \in (0, 1)$. The repo README explicitly notes reliance on a linked SGLang PR/fork for DFlash + adaptive-length runtime arguments.

### 2.3 Adaptive Length Head
To address token-level variance and cut target verification waste ([arXiv:2607.19223](https://arxiv.org/abs/2607.19223)):
- **Architecture & inputs:** A lightweight auxiliary head attached to the diffusion drafter's hidden states ($h_t \in \mathbb{R}^{k \times H}$), described in search excerpts as a linear projection (+ activation such as SiLU) / lightweight MLP predicting the expected acceptance length/ratio on the fly.
- **Training target & loss:** Trained with **Mean Squared Error (MSE)** directly against observed target verification outcomes (zero extra labeling cost):
  $$\ell_{\mathrm{len}} = (\hat{a} - a)^2$$
  Crucially, **gradients from $\ell_{\mathrm{len}}$ are detached** from the diffusion drafter backbone so the regression objective never conflicts with the OPD reverse-KL gradients.
- **Inference-time length selection:** Scales the predicted length $\hat{a}$ by an **adaptive length scale factor $\gamma$** to truncate candidate draft blocks dynamically before target verification. Ablations reported in the paper indicate robustness across $\gamma \in [0.8, 1.3]$, with $\gamma = 1.0$ generally achieving the best balance between acceptance length ($\tau$) and verification cost.

### 2.4 Primary-Source Experimental Results & Verification Gaps
- **Verified headline claims ([arXiv:2607.19223](https://arxiv.org/abs/2607.19223)):**
  - Up to **5.3× speedup** over standard autoregressive decoding.
  - Up to **66% higher average throughput** than prior state-of-the-art speculative decoding baselines (compared against EAGLE-3, MTP, and DFlash), with the largest gains under **high concurrency** where fixed-length speculative decoding degrades.
  - Evaluated across dense and MoE target families (search results specifically reference `Qwen3-8B` / `Qwen3-8B-AdaFlash` and `Qwen3-Coder-30B-A3B`) and standard reasoning/code/chat benchmarks (GSM8K, Math500, HumanEval, MBPP, MT-Bench).
- **Unverified gaps (not directly inspectable via `search_web`):**
  1. Exact per-element formula inside $\min(\cdot, \delta)$ (whether raw $q(y)\log(q(y)/p(y))$, $|\cdot|$, or $\max(0, \cdot)$) and exact values of $\alpha$, $\delta$, and $\beta$.
  2. Exact layer layout/width/activation of the Adaptive Length Head and exact rounding/clamping rule turning $\gamma \hat{a}$ into an integer draft length $k' \in [1, k]$.
  3. Exact OPD training hyperparameters (optimizer, LR, batch size, rollout buffer, checkpoint hot-swap frequency, warmup steps, GPU count and SKU — e.g., H100/H200/A800).
  4. Complete numerical results tables: exact `tok/s`, speedup ratios, and mean acceptance lengths ($\tau$) per model, per dataset, and per concurrency level.
  5. Exact ablation numbers separating (a) OPD alone vs. (b) Adaptive Length Head alone vs. (c) reverse-KL vs. forward-KL vs. clipping threshold $\delta$.

---

## 3. Adaptive Verification & Adaptive Drafting in Serving Engines & Related Work

### 3.1 vLLM Adaptive Verification (AV)
- **Primary sources:**
  - `vllm-project/vllm` **PR #47808** & blog *"Adaptive Verification in vLLM: DSpark confidence-scheduled verification"* (August 2026, `vllm.ai`).
  - `vllm-project/vllm` **PR #52228** & blog *"Adaptive Verification Without a Confidence Head"* (Oct 14, 2026, Giancarlo Delfin / Inferact, `vllm.ai`).
  - `vllm-project/vllm` **PR #60229** (`[Spec Decode][GLM-5.3-Flash] Support adaptive verification`) and `docs/features/speculative_decoding/adaptive_verification.md`.
  - Core v1 worker modules: `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` (`AdaptiveVerificationManager`), `acceptance_estimator.py`, `cost_surface.py`, `vllm/v1/worker/gpu/spec_decode/dflash/`, `vllm/v1/spec_decode/dflash.py`, and `vllm/v1/sample/rejection_sampler.py`.
- **How it works:**
  - Enabled via `enable_adaptive_verification: true` in `--speculative-config`.
  - **Startup cost surface (`batches_to_profile` + `cost_surface.py`):** Dummy runs profile step latency $T(B)$ across `(num_reqs, num_tokens)` shapes up to `max_num_batched_tokens`.
  - **Online logistic acceptance estimator (`acceptance_estimator.py`, PR #52228):** For drafters **without** a dedicated confidence head (**DFlash**, **DFlash 2**, **EAGLE**, **MTP**), vLLM predicts per-position acceptance probability from a single scalar feature — the **log-odds of the drafter's top token** — using a shared slope $\omega$ and per-position intercepts $\beta_i$ ($K + 1$ parameters for block size $K$):
    $$\text{logit}(p_i) = \omega \cdot \text{logit}(q_{\max}) + \beta_i, \qquad p_i = \sigma(\omega \cdot \text{logit}(q_{\max}) + \beta_i)$$
    Coefficients $(\omega, \beta_i)$ are continuously refitted online against actual target accept/reject feedback (`record_confidences` from `model_runner.sample_tokens`).
  - **Survival probability & global cross-request budget (`get_num_tokens`):** Each `(request, position)` draft slot is scored by its cumulative survival probability $S_{r,i} = \prod_{j=1}^{i} p_{r,j}$. All active requests compete globally for budget $B^*$ solved by a GPU-side Triton binary-search kernel over `varlen` decode graphs to maximize $\sum_{(r,i)\in \text{top-}B} S_{r,i} / T(B)$ without CPU–GPU sync.
  - **Varlen compaction (`compact_batch`):** Variable per-request verify lengths $k_r \in [0, K]$ are compacted via `num_scheduled_tokens_np` and `cu_num_logits_np` and verified under `FULL_AND_PIECEWISE` varlen CUDA graphs.
- **DFlash-specific serving findings:**
  - DFlash2's candidate selector scores `unary(candidate) + dot(predecessor_codebook(prev) * hidden_projection(hidden), successor_codebook(candidate))`, feeding confidence proxies into AV.
  - Across vLLM DFlash/DFlash 2 concurrency sweeps (`c64` to `c128`), raising the CUDA graph capture limit above the default ~1,024 tokens (e.g., 1,024–6,144) prevents mixed prefill+decode steps from falling back to eager mode.
  - Attention backends must support GPU-side query lengths without CPU sync; upstream issues (e.g., `#72991`, `#72100`) note edge cases when `num_speculative_tokens` mismatches trained `block_size` or dynamic truncation boundaries.

### 3.2 SGLang, SpecForge & llama.cpp / `buun-llama-cpp`
- **SGLang (`sgl-project/sglang`):**
  - **[Issue #23705](https://github.com/sgl-project/sglang/issues/23705)** (*"[Roadmap] Adaptive Speculative Decoding Roadmap"*): makes speculative depth a runtime decision rather than static config, observing `accept_lens`, batch size, and sequence lengths with EMA-smoothed cost-aware policies.
  - Linked PRs: **PR #21599** (adaptive `speculative_num_steps` for EAGLE `topk=1`), **PR #23336** (Spec V2 support), **PR #23994** (`step = 0` probing to dynamically disable drafting while keeping draft KV warm), and **PR #37274** (custom policy configs). SGLang also supports DFlash / DFlash2 with draft KV ring and DDTree structures; AdaFlash uses its own SGLang fork/PR.
- **SpecForge (`sgl-project/SpecForge`):** SGLang-native training/export pipeline supporting DFlash and DFlash 2 alongside EAGLE-3.
- **Upstream llama.cpp (`ggml-org/llama.cpp`):** Provides static draft bounds (`--spec-draft-n-min`, `--spec-draft-n-max`, `common_params_speculative_draft`) and probability-based early exit (`--spec-draft-p-min`) in `common/common.h` and `common/speculative.cpp`; fully dynamic runtime depth adjustment remains under community discussion (e.g., `#23738`).
- **`buun-llama-cpp` (local fork inspected directly on `i12400`, `~/buun-llama-cpp/common/speculative-dflash-adaptive.h` & `common/speculative.cpp`):**
  - Implements `common_speculative_dflash_adaptive` specifically for DFlash2:
    - **Context-bucketed timing calibration (`calibration`):** Tracks per-depth minimum steady-cost latency envelope (`count` capped at 3) within power-of-two position buckets (`2048, 4096, ...`) to exclude cold warmup spikes and graph setup penalties.
    - **Conditional survival tracking:** Updates `attempts[i]` and `matches[i]` strictly for `i <= accepted + 1`, preventing shallow caps from censoring unobserved tails.
    - **Depth sweep & hysteresis:** Sweeps landmarks `{selected, ceiling, 7, 2}`, picks depth minimizing `us / (1 + sum(survival) + extra)` with `0.97` hysteresis, and runs `probe_up` immediately when prefixes saturate (`saturated > 0`) and an optimistic tail bound beats the current depth by `0.97`.
    - **Causal block shrinking:** For causal DFlash2 with `n_seq == 1`, shrinks the draft block forward width dynamically to `min(block_size, max(3, n_draft + 1))` and fused inject rows to `min(oneg_n_inject, max(n_acc + 1, n_draft + 2))`.
    - **Pre-gate exponential backoff (`pregate`):** After consecutive empty drafts, skips draft calls for `1, 2, 4, 8` cycles (capped at 8, reset immediately on any emit).

### 3.3 Closely Related Primary-Source Papers
- **DSpark** — Cheng et al. (Peking University & DeepSeek-AI), *"DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation"*, [arXiv:2607.05147](https://arxiv.org/abs/2607.05147). Combines a parallel diffusion backbone with a lightweight low-rank Markov sequential head, a native confidence head, and a hardware-aware scheduler.
- **TreeSpark** — *"TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding"*, [arXiv:2609.22098](https://arxiv.org/abs/2609.22098); official code [`PopSoda2002/TreeSpark`](https://github.com/PopSoda2002/TreeSpark). Reads parent-conditioned distributions directly from a DSpark/DFlash-style Markov head, calibrates them into edge-acceptance estimates, expands a **draft tree best-first** under a **load-adaptive threshold $\theta$** (expanding when idle, shrinking toward a linear chain under load), and uses sibling sampling without replacement to stay lossless at any temperature. Reports **15–25% more accepted tokens/round** and **8–14% faster single-request wall-clock speed** than tuned chain decoding.

---

## 4. Relevance & Implementation in Pyroclast (`dflash2` Branch)

### 4.1 Qwen4 35B-A3B DFlash2 / DMTP / DSpine2 (Sparse MoE)
On the `dflash2` branch, Pyroclast also runs DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, causal 5-layer GQA, `block_size = 8`, `TAPS = [20, 24, 28, 32, 36]`, `MAX_DRAFTS = 5` due to `VT = 6`), DMTP, and DSpine2 for **Qwen4 35B-A3B** ([dflash.rs](file:///home/klchen/open/Pyroclast/src/qwen4/dflash.rs), [graph.rs](file:///home/klchen/open/Pyroclast/src/qwen4/graph.rs), [qwen4_dflash.cpp](file:///home/klchen/open/Pyroclast/kernels/qwen4_dflash.cpp)).

Baseline Spec-Bench results before adaptive length ([2026-12-27-qwen4-dflash2-spec-bench/README.md](file:///home/klchen/open/Pyroclast/docs/bench-results/2026-12-27-qwen4-dflash2-spec-bench/README.md), `i12400`, RX 7900 XTX, `UD-Q4_K_XL --table disk --reserve 2`, `temp=0`):
- **DFlash2 vs MTP:** DFlash2 won decisively on `math_reasoning` (**325.6** vs **272.9 tok/s**, 4.27 vs 2.90 tok/pass) and edged ahead on `rag` (255.5 vs 252.2), but **trailed MTP** on `qa` (**206.3** vs **222.7 tok/s**) and `mt_bench` (**215.1** vs **220.0 tok/s**), tying overall (229.0 vs 230.5 tok/s).
- **Three concrete defects in the pre-adaptive Qwen4 DFlash2 path** ([graph.rs](file:///home/klchen/open/Pyroclast/src/qwen4/graph.rs#L2766-L2790)):
  1. **`all < self.opt.bar * 1.6` premature break** copied from sequential MTP (intended to skip serial draft steps; pointless after DFlash2 has already drafted all positions in parallel).
  2. **Slow 50-cell lookup table `trust[i][bin(prob)]`** (`[f32; 10]` × 5 positions, linear step `0.03`), slow to calibrate across domain shifts and unable to share slope across positions.
  3. **Fixed `--bar 0.35` blind to MoE pass cost `T_pass(n)`:** extra verified tokens on a sparse MoE trigger cold/union experts and linear pass-time growth, unlike a dense model.

### 4.2 Muse Glimmer 1.5 30B DFlash2 (Dense)
Pyroclast runs full 15-token parallel block drafting + conditional draft trees for dense **Muse Glimmer 1.5 30B**:
- [draft.rs](file:///home/klchen/open/Pyroclast/src/muse/draft.rs#L8-L44): `BLOCK = 16`, `TAPS = [2, 14, 26, 38, 50]`, `conv_kernel_size = 2`, `conv_group_size = 16`, `RANK = 256`, `selector_top_k = 16`.
- [engine.rs](file:///home/klchen/open/Pyroclast/src/muse/engine.rs#L46-L47), [branches()](file:///home/klchen/open/Pyroclast/src/muse/engine.rs#L801-L828): best-first conditional tree expansion with fixed `FLAT = 0.7`, `LEAST = 0.02`, plus `Pace` ([engine.rs](file:///home/klchen/open/Pyroclast/src/muse/engine.rs#L113-L133)) switching between `NARROW = 8` and `WIDEST = 16`.
- [chats.rs](file:///home/klchen/open/Pyroclast/src/muse/chats.rs#L33-L45): `Pays` per-concurrency EMA toggling drafting on/off, `surest`/`still` draft-tail reuse, and previously a uniform `WIDEST / n_chats` split across concurrent chats.

### 4.3 Side-by-Side Comparison

| Dimension | AdaFlash (`arXiv:2607.19223`) | vLLM AV (`#47808`, `#52228`, `#60229`) | `buun-llama-cpp` (`speculative-dflash-adaptive.h`) | Pyroclast Adaptive DFlash (`src/adaptive.rs`) |
|---|---|---|---|---|
| **Draft weights adapted online?** | **Yes** (async reverse-KL OPD) | No | No | No (inference-only engine) |
| **Acceptance calibration** | Adaptive Length Head (MSE) | Online logistic `w·logit(q_max)+b_i` | Conditional empirical `matches[i]/attempts[i]` | Online logistic `w·logit(q_max)+b_i` (damped diagonal IRLS) |
| **Latency / cost surface** | Implicit via `γ` | Startup-profiled `cost_surface.py` + Triton binary search | Context-bucketed min-envelope per depth | Min-envelope (first 3) + outlier-clamped EMA + monotonic linear fit |
| **Causal draft block sizing** | Truncate verify block | Full draft; verify pruned | `min(block_size, max(3, n_draft+1))` | Dynamic `draft_cap` with saturation expand + 16-pass probe |
| **Empty-draft backoff** | N/A | Budget = 0 under load | `pregate` (`1, 2, 4, 8`) | `should_skip_draft()` (`1, 2, 4, 8`), KV kept warm |
| **Multi-slot allocation** | Scheduler smoothing `β` | Global top-*B* survival across requests | Per-sequence | Global top-*B* `allocate_slots()` across `--slots` |
| **Losslessness guarantee** | Yes | Yes | Yes | Yes — bit-identical `same` / `check` / `verify_tree` |

### 4.4 Implemented Architecture (`--adaptive auto|on|off`)
Implemented with **zero HIP kernel changes** in [adaptive.rs](file:///home/klchen/open/Pyroclast/src/adaptive.rs) and wired into Qwen4 (`src/engine.rs`, `src/qwen4/graph.rs`) and Muse Glimmer (`src/muse/engine.rs`, `src/muse/chats.rs`):
- `--adaptive auto` (default) enables adaptive length automatically for Qwen4 `DFlash` / `Dmtp` / `DSpine2` and Muse `DFlash2`, leaving plain MTP / NemoChonk / DeepSeek unchanged unless `--adaptive on` is passed.
- Qwen4 DFlash2 uses dynamic causal `draft_len` (`2..=5`, already supported by `df_mul_*_t1..t6`), `select_verify` maximizing `(1 + sum S_j) / (T_draft(d) + T_pass(1 + k))` (including `k = 0` backoff), and `observe_verify` updating the logistic calibrator and cost surface.
- Muse Glimmer calibrates edge acceptance probabilities in `branches()` online and replaces uniform `WIDEST / n_chats` splitting in `together()` with global top-*B* `allocate_slots()` competition.
- **Measured A/B Spec-Bench results (`i12400`, RX 7900 XTX, `Qwen4-35B-A3B-UD-Q4_K_XL --table disk --reserve 2 --draft ~/Strata-data/dflash2-hf`, 60 questions / 70 turns, `temp=0`):**
  - Overall: **220.3 → 227.9 tok/s (+3.4%)**, `tok/pass` **2.52 → 2.66**, `draft/pass` **2.15 → 2.42**, `accept` **71.0% → 68.3%**, `ms/pass` **11.39 → 11.59**.
  - Per task: `mt_bench` **+2.7%** (205.2 → 210.7), `translation` **+4.4%** (240.5 → 251.1), `summarization` **+7.0%** (215.2 → 230.3), `qa` **+3.0%** (203.7 → 209.8), `math_reasoning` **+1.7%** (325.4 → 330.9), `rag` **-1.6%** (259.3 → 255.1).
  - Full data & iteration log: [2026-12-29-qwen4-dflash2-adaptive/README.md](file:///home/klchen/open/Pyroclast/docs/bench-results/2026-12-29-qwen4-dflash2-adaptive/README.md).
  - Key engineering lessons confirmed by live telemetry (`PYROCLAST_ADAPTIVE_DEBUG=1`):
    1. `pass_ms` timing boundaries must match identically between `n = 1` and `n >= 2` (both including SSD PLE reads via `self.now`).
    2. Never compare `best_tps` against `1 / T_pass(1)` after `T_draft` is already paid (sunk-cost error).
    3. Clamp `logit(q)` (`±5.5`), use slow curvature decay (`0.995`) with bounded per-step Newton deltas (`±0.08`/`±0.15`), and keep L2 regularization weak (`REG = 0.005`) so single mismatches cannot oscillate `w` or bias intercepts.
    4. Return the regularized affine fit `a + b * (n - 1)` directly in `est_pass_ms` to avoid cache-warmth flat plateaus.

---

## 5. Primary Source Index

1. **DFlash:** Jian Chen, Yesheng Liang, Zhijian Liu. *"DFlash: Block Diffusion for Flash Speculative Decoding."* [arXiv:2602.06036](https://arxiv.org/abs/2602.06036). Official repo: `z-lab/dflash`.
2. **DFlash 2:** Inco AI & Z-Lab. *"DFlash 2: Keep drafting parallel."* Blog post, Aug 18, 2026 (`inco.ai/blog/dflash2`).
3. **AdaFlash:** Yu-Yang Qian, Hao-Cong Wu, Chen Chen, Jiacheng Sun, Zhenhua Dong, Peng Zhao, Zhi-Hua Zhou. *"AdaFlash: Adaptive Speculative Decoding via On-Policy Distilled Diffusion Drafters."* [arXiv:2607.19223](https://arxiv.org/abs/2607.19223). Official repo: [`LAMDA-effML/AdaFlash`](https://github.com/LAMDA-effML/AdaFlash).
4. **vLLM Adaptive Verification:** PR `#47808` (*"Adaptive Verification in vLLM: DSpark confidence-scheduled verification"*, `vllm.ai`, Aug 2026); PR `#52228` (*"Adaptive Verification Without a Confidence Head"*, Giancarlo Delfin / Inferact, Oct 14, 2026, `vllm.ai`); PR `#60229` (`[Spec Decode][GLM-5.3-Flash] Support adaptive verification`, `vllm-project/vllm`); `docs/features/speculative_decoding/adaptive_verification.md`; `vllm/v1/worker/gpu/spec_decode/{adaptive_verification.py,acceptance_estimator.py,cost_surface.py}`.
5. **SGLang Adaptive Speculative Decoding Roadmap:** [`sgl-project/sglang#23705`](https://github.com/sgl-project/sglang/issues/23705) (PRs `#21599`, `#23336`, `#23994`, `#37274`).
6. **llama.cpp & `buun-llama-cpp`:** `ggml-org/llama.cpp` (`common/common.h`, `common/speculative.cpp`); `buun-llama-cpp` local fork on `i12400`: `~/buun-llama-cpp/common/speculative-dflash-adaptive.h` and `~/buun-llama-cpp/common/speculative.cpp`.
7. **DSpark:** Xin Cheng et al. *"DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation."* [arXiv:2607.05147](https://arxiv.org/abs/2607.05147).
8. **TreeSpark:** *"TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding."* [arXiv:2609.22098](https://arxiv.org/abs/2609.22098). Official repo: [`PopSoda2002/TreeSpark`](https://github.com/PopSoda2002/TreeSpark).
9. **Pyroclast source & benchmark files:**
   - [adaptive.rs](file:///home/klchen/open/Pyroclast/src/adaptive.rs)
   - [engine.rs](file:///home/klchen/open/Pyroclast/src/engine.rs)
   - [dflash.rs](file:///home/klchen/open/Pyroclast/src/qwen4/dflash.rs)
   - [graph.rs](file:///home/klchen/open/Pyroclast/src/qwen4/graph.rs)
   - [qwen4_dflash.cpp](file:///home/klchen/open/Pyroclast/kernels/qwen4_dflash.cpp)
   - [draft.rs](file:///home/klchen/open/Pyroclast/src/muse/draft.rs)
   - [muse/engine.rs](file:///home/klchen/open/Pyroclast/src/muse/engine.rs)
   - [muse/chats.rs](file:///home/klchen/open/Pyroclast/src/muse/chats.rs)
   - [2026-12-27-qwen4-dflash2-spec-bench/README.md](file:///home/klchen/open/Pyroclast/docs/bench-results/2026-12-27-qwen4-dflash2-spec-bench/README.md)
