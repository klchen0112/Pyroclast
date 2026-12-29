# Qwen4 35B-A3B 投机解码（Speculative Decoding）方案调研报告

> 调研日期：2026-12-26  
> 调研范围：Pyroclast 仓库源码（一手代码与实测文档） + 上游官方/社区公开资料（`Qwen/Qwen4-35B-A3B`、`unsloth/Qwen4-35B-A3B-GGUF`、vLLM、SGLang、llama.cpp、TensorRT-Edge-LLM、MLX、DFlash2、Suffix Decoding、LookAtMyQuant 等）。  
> 原则：所有结论、参数与基准数据均溯源至仓库内精确文件路径/符号或本次 `search_web` 实际返回的一手来源；未查到公开一手来源的项目明确标注为「未查到一手公开来源 / 暂无官方支持」。

---

## 1. 概览对照表

| 方法类别 | 上游及主流推理引擎支持 | Pyroclast 当前支持 | 与 Qwen4 35B-A3B 架构适配度 | 主要一手来源 |
| --- | --- | --- | --- | --- |
| **原生 MTP（Multi-Token Prediction）** | **官方原生支持**；`Qwen/Qwen4-35B-A3B` 内置约 2B MTP 模块（`nextn`）。vLLM（`--speculative-config '{"method": "mtp", ...}'`）、SGLang（`NEXTN` / `MTP`）、llama.cpp（`--spec-type draft-mtp`，可选内置或 `-md` 外置）、TensorRT-Edge-LLM、MLX 社区（MTPLX / oMLX）均已支持。 | **已完整支持**。支持内置 MTP（`UD-Q4_K_XL`、`UD-Q3_K_XL`、`Unbound`、`GSQ-RCO`）和外置 `mtp-*.gguf`（如 `UD-Q8_K_XL`、`NVFP4`）。每次最多草拟 `DRAFTS = 3` 个 token，受限于 `SHORT = 32768` 词表子集、`SEEN = 2048` 滑窗及 `trust` 自适应阈值。 | **极高**。与主模型共享 4 流超连接残差表示（`WIDE = 8192`）与词表，单层 Attention+MoE 开销小，且支持线性链式验证，无跨架构词表失配。 | `src/qwen4/model.rs` (`Draft`, `Draft::load`)；`src/qwen4/graph.rs` (`DRAFTS`, `SEEN`, `SHORT`, `draft`, `draft_step`)；`docs/MODELS.md`；`unsloth/Qwen4-35B-A3B-GGUF` |
| **Prompt Lookup / N-gram 匹配** | **广泛支持**。vLLM（`method: "ngram"`）、llama.cpp（`ngram` / `ngram-map` / `ngram-mod`）；SGLang 对 Qwen4 的 n-gram 投机路径处于追踪/讨论中，未查到稳定默认配方。 | **已完整支持（含代码去行号增强）**。`Lookup` 维护对话原文 `said` 与预处理文本 `ready`（`src/source.rs` 剥离 3 行以上连续编号文件行号），按匹配长度分 8 桶统计接受率 `rate: [f32; 8]`，优先于 MTP 触发；单次最多复制 `widest() - 1`（≥22 GiB 卡为 5，＜22 GiB 卡为 3）。 | **极高（代码/编辑/复述场景）**。零权重、零显存/带宽开销、无额外专家冷缺失；与线性链验证天然契合，在长代码复制场景下收益显著。 | `src/engine.rs` (`Lookup`, `Runs`)；`src/source.rs` (`Sources`, `files`, `numbered`)；`docs/bench-results/2026-12-23-copies/README.md`；vLLM 文档；llama.cpp 源码/文档 |
| **Suffix Decoding（ArcticInference）** | **上游框架支持**。vLLM 通过 `speculative_config: {"method": "suffix", ...}`（依赖 `arctic-inference`，新版 vLLM 推进 GPU-native 路径）支持通用 Suffix Decoding；但**未查到**针对 Qwen4-35B-A3B 的专门官方 Suffix Decoding 基准或预设配方。 | **未直接支持**（当前仅实现基于 3-token 哈希链的轻量 `Lookup`，未引入跨请求语料 Suffix Tree / 频次树动态预算）。 | **高（Agent/多轮工具/代码库场景）**。训练无关、零额外参数，与 Qwen4 长上下文和 MoE 带宽特征匹配；但树形候选需退化为线性前缀或解决 GDN 状态分支回滚。 | vLLM 文档；Snowflake Arctic Inference 博客 |
| **DFlash / DFlash2（块扩散并行草拟）** | **已有多个 Qwen4-35B-A3B 社区/合作方权重与 SGLang 配方**。`RadixArk/Qwen4-35B-A3B-Dflash2`（约 395M 参数、5 层 GQA、block_size=8、taps `[19, 23, 27, 31, 35]`）、`incoai/Qwen4-35B-A3B-DFlash2`（长上下文微调）、`emee-ai/Qwen4-35B-A3B-Dflash2`；SGLang 与 TensorRT-Edge-LLM 均有对应适配/配方。 | **Qwen4 引擎未支持**（Pyroclast 目前仅在 **Muse Glimmer 1.5 30B** 稠密模型引擎上实现了 DFlash2 15-token 树形草拟）。 | **中高（高带宽/全驻留卡）**。块并行一次提出 7 个候选（anchor+7），但需抽取目标模型 5 个深层隐藏状态（`[19, 23, 27, 31, 35]`），且若做树形验证将受制于 GDN 状态快照内存；在单卡 24 GB 离线 MoE 引擎中若草拟 8 token 会触发 Pyroclast 现有 kernel 寄存器溢出。 | `RadixArk/Qwen4-35B-A3B-Dflash2`；`incoai/Qwen4-35B-A3B-DFlash2`；`src/muse/draft.rs`；`src/muse/engine.rs`；`AGENTS.md` |
| **DSpine2（腾讯优图，逐层因果注入并行草拟）** | **官方开源权重与原生引擎支持**。`tencent/Qwen4-35B-A3B-DSpine2-b8`（约 0.6B 参数、`block_size = 8`：1 anchor + 7 proposals），包含 Adjacent Causal Injection、CLSM（`zero_draft_kv`）、SDCB 与 Causal Tail Corrector；SGLang、vLLM 原生支持，社区已有 MLX 移植。 | **未支持**。 | **高（长上下文/SGLang/vLLM 部署优选）**。CLSM 直接复用 Qwen4 的 QSA 稀疏 KV 与 GDN 状态（零额外草稿 KV），64K–128K 长上下文下模型卡报告整体平均接受长度 > 4 tokens/步；但算子定制且与目标层 QSA/GDN 强耦合，接入 Pyroclast 仍受限于 `VT = 6` 上限。 | `tencent/Qwen4-35B-A3B-DSpine2-b8`；`Tencent/DSpine` |
| **DMTP（MTP 锚定首 token + DFlash2 并行块草拟）** | **开源权重与论文发布**。`Piggy12/Qwen4-35B-A3B-dmtp`（Apache 2.0，约 0.4B BF16 参数 / ~0.7–0.8 GB，`DFlash2DraftModel`，`block_size = 8`：5 层 = 4 sliding + 1 full + 轻量 MTP residual adapter）；论文 `arXiv:2611.37561` 报告长上下文接受长度较 DFlash/DFlash2/MTP 最高提升 **+35.6%**。 | **未支持**（但 Pyroclast 已有 Qwen4 原生 MTP 路径与 Muse DFlash2 实现）。 | **高**。结合原生 MTP 首 token 高准确率与 DFlash2 并行尾块优势，无需像 DSpine2 那样透传 QSA KV 与 GDN 状态；接入 Pyroclast 需新增 5 层草拟 + residual adapter，并仍受限于 `VT = 6` 上限。 | `Piggy12/Qwen4-35B-A3B-dmtp`；`arXiv:2611.37561` |
| **同族小模型 Draft Model** | **暂无官方 Qwen4 小模型**。公开检索确认 Qwen4 开源系列目前主要为 `Qwen/Qwen4-35B-A3B`（及其 FP8 版），**不存在** Qwen4 2B / 4B / 8B / 9B 等同代小模型（这些尺寸属于 Qwen3.5 系列）。 | **未支持**。 | **低（目前受阻）**。缺少官方同代同词表（248,320 vocab）且含兼容 PLE/架构的小模型；跨代使用 Qwen3.5 需处理词表与分布差异。 | Hugging Face `Qwen/` 检索结果；`src/qwen4/model.rs` (`VOCAB = 248320`) |
| **EAGLE / EAGLE-3 / EAGLE-4** | **未查到 Qwen4-35B-A3B 公开官方/已验证权重**。Web 检索中提及 EAGLE-4 作为通用投机解码概念存在，但未在 Hugging Face 查到针对 `Qwen/Qwen4-35B-A3B` 的官方或已验证 EAGLE / EAGLE-3 / EAGLE-4 checkpoint。 | **未支持**。 | **中（理论上可行，缺权重与树形限制）**。特征级自回归头需适配 Qwen4 的 4 流残差表示；若采用动态树验证同样面临 GDN 状态回滚和 MoE 多 token 专家并集膨胀问题。 | Hugging Face 检索结果（未查到一手权重） |
| **Medusa** | **未查到 Qwen4-35B-A3B 公开官方/已验证权重**。 | **未支持**。 | **低-中**。原生 MTP 已实质承担「内置预测头」角色，且多头笛卡尔积树验证在混合线性注意力与稀疏 MoE 下性价比低于 MTP/DFlash2。 | Hugging Face 检索结果（未查到一手权重） |
| **领域微调 MTP（CodeMTP 等）** | **已有社区权重**。`beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP` 与 `beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`（含 `Qwen4-35B-A3B-MTP-coding-BF16.gguf`），保持主模型权重逐字节不变，仅微调 MTP 头以提升代码生成接受率（来源摘要称 vLLM 约 +15–17%、llama.cpp 约 +20%）。 | **架构直接兼容（外置 `mtp-*.gguf` 路径）**，但尚未在 Pyroclast 仓库内实测验证（需注意 Pyroclast 默认 `draft_near` 查找 `mtp-` 前缀文件，可通过 `--draft FILE` 显式指定）。 | **极高**。不改变主模型分布，不增加 VRAM/验证步长，仅提高代码场景 MTP 接受率。 | `beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP`；`beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`；`src/main.rs` (`--draft`) |
| **超轻量量化专用 Drafter（LookAtMyQuant 等）** | **已有社区实验项目**。`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter`（约 51.9 MB 4-bit drafter，仅适配 `lookatmyquant` / `lamq` 运行时的 MLX 与 CUDA 后端，来源摘要称 ~1.87 tokens/verify step）。 | **未支持**（私有格式与运行时）。 | **中（仅限其专属量化栈）**。 | `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter` |

---

## 2. Qwen4 35B-A3B 架构特征对 Speculative Decoding 的约束

根据 Pyroclast 源码（`src/qwen4/sizes.rs`、`src/qwen4/model.rs`、`src/qwen4/graph.rs`）与 `docs/MODELS.md`，Qwen4 35B-A3B 的关键结构及对投机解码的硬约束如下：

### 2.1 Hybrid 线性注意力（30 层 Gated DeltaNet + 10 层稀疏注意力）与状态回滚开销
- **层分布**：共 40 层（`BLOCKS = 40`），其中 30 层为 Gated DeltaNet（GDN）线性注意力，10 层为带块索引器的稀疏注意力（`ATTN = 10`，位于 block 3, 7, ..., 39，`src/qwen4/sizes.rs` L5–L7、`src/qwen4/model.rs`）。
- **单份循环状态体积**（`src/qwen4/graph.rs` 中 `CONV`/`SSM`/`PAST`/`STATE` 定义）：
  - `GCONV = (2 * 16 + 32) * 128 = 8192` → 卷积状态 `CONV = GCONV * 3 * 4 = 98,304` 字节（96 KiB/层）
  - SSM 状态 `SSM = HV * 128 * 128 * 4 = 32 * 128 * 128 * 4 = 2,097,152` 字节（2 MiB/层）
  - 30 层 GDN 合计 `PAST = 30 * (98,304 + 2,097,152) = 65,863,680` 字节（≈ 62.81 MiB）
  - 加上 9 个 token 的 4 流 n-gram 卷积历史 `9 * WIDE * 4 = 9 * 8192 * 4 = 294,912` 字节
  - **单份完整状态 `STATE = 66,158,592` 字节（≈ 63.09 MiB）**
- **对投机解码的直接影响**：
  - 传统纯注意力模型（如 Muse Glimmer）回滚被拒绝的草稿 token，只需丢弃或重排 KV cache 槽位（`m_move`）。
  - Qwen4 必须为验证 pass 中的**每一步**保留一份 63.09 MiB 的 GDN 循环状态，否则一旦中间某一步猜错，无法直接回退。Pyroclast 在 `src/qwen4/graph.rs` 中采用环形缓冲 `RING = VT + 1 = 7`（总计约 441.6 MiB）；在显存小于 `ROOMY = 22 GiB` 的显卡上降为 `FEW_STATES = 5`（省下 2 份状态 ≈ 132.3 MB / 126.2 MiB，将 `widest()` 从 6 降到 4，`AGENTS.md`）。
  - **为什么线性链验证远优于树形验证**：如果验证 16 个分支节点（树形），要么需要给每个节点维护独立 GDN 状态副本（17 × 63 MiB ≈ 1.07 GiB），要么必须写复杂的树形分叉快照与回溯拷贝 kernel；而在单张 24 GB 卡上，这些显存本来可以直接用来多常驻数百个 MoE 专家或扩大上下文。

### 2.2 Per-Layer Token Embeddings（PLE / N-gram Embedding / Engram 表）
- **规模与访存**（`src/qwen4/sizes.rs` L21–L25、`src/qwen4/model.rs` `ple_table_bytes`、`docs/MODELS.md`）：
  - 词表维度 `PLE_W = 128`，总行数 `PLE_ROWS = 160,003,584`（16 个素数哈希桶）。
  - 按量化格式占用 RAM/磁盘：
    - `IQ4_NL`：11,520,258,048 字节（≈ 10.7 GiB）
    - `FP8 (F8)`：20,480,458,752 字节（≈ 19.1 GiB）
    - `Q8_0`：21,760,487,424 字节（≈ 20.3 GiB）
    - `BF16`：40,960,917,504 字节（≈ 38.1 GiB）
  - 每个 token 依赖当前 token 与前两个 token（`t[0], t[1], t[2]`）哈希出 16 行（`rows_of` in `src/qwen4/model.rs`）。
- **对投机解码的直接影响**：
  - 当内存紧张开启 `--table disk`（表驻留 SSD）时，GPU kernel 不能在内部阻塞等待 SSD（会触发驱动超时重置），因此 Pyroclast 启用 `step_by_step()`，关闭普通单 token 提前入队（`AHEAD`），并在 `draft()` 中每猜出一个草稿 token 就立刻调用 `self.soon(&more)` 异步预取该候选 token 对应的 16 行 n-gram 嵌入（`src/qwen4/graph.rs` `draft` / `Near`），掩盖 SSD 读取延迟。
  - 这意味着**草稿必须提前产生完整 token ID**，且树形大分支会导致大量无效的随机 SSD 行读取（放大 I/O 压力）。

### 2.3 MoE 专家激活（256 选 8 + 1 共享）与显存换入 / 带宽成本
- **模型规模**（`docs/MODELS.md`、`src/qwen4/sizes.rs`）：
  - 40 层 × 256 个路由专家 = 10,240 个专家；每 token 激活 8 个路由专家 + 1 个共享专家（约 3B 激活参数）。
  - 24 GB 显卡上，4-bit 约有 3/4 专家常驻 VRAM，8-bit 约有一半常驻 VRAM（`docs/HOW-IT-WORKS.md`）。`Unbound` Q4_K_M-Paired 在 24 GB 上常驻 8,573 / 10,240 个专家（`docs/MODELS.md`）。
- **对投机解码的直接影响（与稠密模型根本不同）**：
  - 在**稠密模型**（如 Muse Glimmer 30B）上，验证 1 个 token 和验证 16 个 token 都需要读取相同的 30B 权重，额外 token 几乎「免费」。
  - 在**稀疏 MoE** 上，如果验证 pass 里包含 `N` 个不同 token（或并发多槽位 `--slots`），它们路由到的专家集合取并集，**冷缺失专家数随 `N` 显著增长**，CPU（或 PCIe `d_route_share`）需要计算/读取的专家总数随之上升！
  - 这解释了 Pyroclast 源码中的两项关键设计：
    1. **多会话共享 pass（`--slots`）的 `Pays` 自适应开关**（`src/engine.rs` `Pays`）：当 3 个及以上对话共享一个 pass 时，默认先关闭 MTP 猜词（因为不同对话的专家重叠率低，猜词行挤占专家带宽得不偿失），运行时持续实测「不猜 / 仅高置信度 `trust >= 0.75` / 全猜」三种模式的 tok/ms。
    2. **单 pass 最大 token 数 `VT = 6` 的寄存器瓶颈**（`AGENTS.md`、`src/qwen4/graph.rs`）：Qwen4 的 decode kernel 在 `VT = 7` 或 `8` 时会出现 VGPR 寄存器溢出（spill），导致单 token 分摊耗时反而高于 `VT = 6`。

### 2.4 严格无损与逐位一致性要求（Exactness）
- Pyroclast 将无损投机解码作为铁律（`AGENTS.md`、`docs/HOW-IT-WORKS.md`）：
  - `pyroclast check` 要求 `1..=widest()` 任意长度的验证 pass 输出与单 token decode **逐位一致（bit-identical）**。
  - `pyroclast same` 使用按绝对位置确定的随机种子 `uniform(seed, pos)`（`src/engine.rs`），验证开启与关闭投机解码生成的文本**完全相同**。
  - 即使是 `d_route_share` 将部分冷专家交给 GPU 直读页锁定 RAM，也规定「是否由 GPU 读取只能取决于当前 token 自身，不能取决于同 pass 的其他 token」，因为 GPU 和 CPU 浮点舍入不同，否则会破坏 `check`。
  - Draft head 本身允许量化/近似（例如 GSQ-RCO 中 draft head 从 4-bit 被舍入到约 3.6-bit，或跨文件借用 MTP 头时做 `as_q8`/round），因为所有猜测都会经由主模型严格验证，只影响速度、绝不影响结果（`docs/MODELS.md`、`src/qwen4/model.rs` `as_q8` / `nearest`）。

---

## 3. 各类 Speculative Decoding 方案详解

### 3.1 原生 MTP（Multi-Token Prediction）

- **上游现状**：
  - `Qwen/Qwen4-35B-A3B` 官方 checkpoint 原生携带约 2B 参数的 MTP 模块（1 层 `nextn` attention + MoE 结构，`config.json` 中通过 `num_nextn_predict_layers` 控制）。
  - `unsloth/Qwen4-35B-A3B-GGUF` 的主量化文件中均已内置 MTP 层；同时在 `MTP/` 目录下提供独立外置文件：`mtp-Qwen4-35B-A3B-Q8_0.gguf`（1.9 GiB）、`Q6_K`、`Q5_K`、`Q4_K`、`BF16`。
  - **llama.cpp**：支持 `--spec-type draft-mtp --spec-draft-n-max 2` 直接使用内置 MTP，或通过 `-md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` 加载外置 MTP；底层使用 `common/speculative.cpp` 与 `llama_set_embeddings_nextn` 传递隐状态（来源：Unsloth 文档、`ggml-org/llama.cpp` 检索结果）。
  - **vLLM**：原生支持 `--speculative-config '{"method": "mtp", ...}'`（来源：vLLM 博客/文档检索结果）。
  - **SGLang**：通过 `--speculative-algorithm NEXTN` / `MTP` 支持（常见配方如 3 steps / top-k 1 / 4 draft tokens，来源：SGLang 检索结果与 Mintlify 文档摘要）。
  - **TensorRT-Edge-LLM**：官方检索结果确认支持 Qwen4-35B-A3B（含 NVFP4）的内置 MTP 与 DFlash2/DDTree 配置。
  - **MLX 生态**：社区项目 `youssofal/MTPLX`、`jundot/omlx` 与 `mlx-community/Qwen4-35B-A3B-*-mtp` 提供 Apple Silicon Metal 核适配，支持加载 `language_model.model.mtp.*` 权重。
- **社区微调 MTP（CodeMTP）**：
  - `beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP` 与 `beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`（提供 `Qwen4-35B-A3B-MTP-coding-BF16.gguf`）通过自蒸馏仅微调 MTP 头，保持主模型权重逐字节不变。来源摘要报告其在代码场景下 vLLM 解码提速约 +15–17%，llama.cpp 约 +20%（注：本次未在本地实测复现）。
- **Pyroclast 实现细节**（`src/qwen4/model.rs`、`src/qwen4/graph.rs`）：
  - **加载优先级**（`src/main.rs`）：显式 `--draft FILE|off` > 同目录/邻近目录的 `mtp-*.gguf`（仅当主文件无内置头时自动借用邻近目录） > 主文件内置 `blk.40.nextn.eh_proj.weight`。
  - **结构优化**：
    - `Draft::load` 读取 `blk.40.nextn.*`，跳过 indexer（`attn` 使用固定 `SEEN = 2048` 滑窗，仅需 K/V，不需要全量稀疏搜索）。
    - 输出头仅计算词表前 `SHORT = 32,768` 个高频 token（占完整 248,320 词表的 13.2%），大幅降低 draft step 的 LM head 带宽开销。
    - 专家常驻策略：`DRAFT_WORTH = 0.5`（低于主模型专家热度的权重，`idlest()` 最后才驱逐草稿专家；`DRAFT_LEAVES = false`），但若 draft 专家未命中显存，Qwen4 35B-A3B 直接跳过该冷专家而不触发 CPU 回调（`src/qwen4/graph.rs` `draft_step`：仅 `NEXT`即 Flash-Next 才开启 `d_route_share` 直读 RAM）。
    - 在线校准与自适应止损：维护 `trust: [[f32; 10]; VT - 1]`（按草稿位置与置信度分桶滑动更新），累积期望接受率低于 `--bar`（默认 `0.35`）即停止继续草拟；当带猜词 pass 的实测单 token 耗时超过无猜词的 `1.02×` 时，触发 `rest = 60` 个 token 的冷却期。
- **优势与局限**：
  - 优势：零分布漂移风险、原生兼容 4 流超连接残差、显存增量可控（Q8_0 独立头 1.9 GiB，内置量化头更小）。
  - 局限：串行自回归产生最多 3 个草稿，且在 `SHORT = 32,768` 之外的罕见 token（如长标识符、冷门中文/符号）无法被 MTP 猜中；冷专家跳过会在显存吃紧时轻微降低接受率。

### 3.2 Prompt Lookup / N-gram 匹配 / Suffix Decoding

- **上游现状**：
  - **vLLM**：原生支持 `speculative_config={"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}`，以及基于 `arctic-inference` 的 `{"method": "suffix", "num_speculative_tokens": 8}`（新版 vLLM 推进 GPU-native 执行路径）。但本次未查到针对 Qwen4-35B-A3B 的专门 Suffix Decoding 官方基准。
  - **llama.cpp**：支持 `--spec-type` 下的 `ngram`、`ngram-map`、`ngram-mod` 等无模型 n-gram 匹配投机模式。
  - **SGLang**：主要配方集中在 MTP 与 DFlash2；未查到面向 Qwen4-35B-A3B 的官方 Suffix Decoding 配方。
- **Pyroclast 实现细节**（`src/engine.rs`、`src/source.rs`）：
  - `Lookup` 维护两个 `Runs` 索引（基于 3-token 滑窗哈希链 `HashMap<[u32; 3], u32>`，每个位置最多回溯 24 次、最长匹配 40 token）：
    - `said`：当前对话已出现的 token 序列；
    - `ready`：通过 `src/source.rs` 预处理的外部/提示词源码。
  - **`src/source.rs` 针对 Coding Agent 的关键优化**：
    - 自动识别提示词中连续 ≥3 行带行号的代码块（支持 `12: `、`12| `、`12|text`、`12\t`、`12→` 等格式），剥离行号后重新编码存入 `ready`。
    - 按匹配来源（`said`/`ready`）与匹配长度（`0..=4`、`5..=8`、`9..=20`、`21+`）维护 8 个在线接受率桶 `rate: [f32; 8]`。
    - 调度优先级：当 `Lookup` 预测率 `> 0.8`（有 MTP 时）或 `> 0.4`（无 MTP 时），直接用文本复制取代 MTP，因为复制零草拟开销且在代码/编辑场景往往能连续猜中整段（上限 `--copy`，在 Qwen4 上受 `widest() - 1` 钳制为 5，＜22 GiB 卡为 3）。
- **实测效果**（来源：`docs/bench-results/2026-12-23-copies/README.md`，RX 7900 XTX 24 GB + Ryzen 9 9950X3D + 96 GB RAM + Windows 11 + ROCm 10.2，temp 0.6）：
  - 从 Pyroclast `0.5.3 → 0.5.4`（新增 `src/source.rs` 去行号 Lookup + Qwen4 `VT` 由 4 升至 6）：
    - **Qwen4 4-bit**：6 个编码任务综合 `312 → 376 tok/s (+20%)`；聊天输出完整文件 `335 → 459 tok/s (+37%)`；通过 write 工具输出完整文件 `326 → 403 tok/s (+24%)`；解释代码 `247 → 240 (−3%)`。
    - **Qwen4 8-bit**：6 个编码任务综合 `205 → 237 tok/s (+16%)`；聊天输出完整文件 `217 → 279 tok/s (+29%)`；通过 write 工具输出完整文件 `213 → 259 tok/s (+21%)`；解释代码 `168 → 173 (+3%)`。
  - 到 `0.5.5` 综合进一步小幅提升至 Qwen4 4-bit `379 tok/s (+21%)`、8-bit `243 tok/s (+19%)`。

### 3.3 同族小模型 Draft Model

- **公开资料核查**：
  - 本次检索确认 `Qwen/` 组织下的 Qwen4 开源主力模型为 `Qwen/Qwen4-35B-A3B`（及 `Qwen/Qwen4-35B-A3B-FP8`）；**未查到** Qwen4 同代的 2B / 4B / 8B / 9B 小模型（这些尺寸属于前代 Qwen3.5 系列）。
- **约束分析**：
  - 使用 Qwen3.5 等跨代小模型作 draft 存在潜在词表/分布/chat template 差异，且缺乏共享隐藏状态与 4 流残差表示，接受率通常低于原生 MTP 与 DFlash2；
  - 在单卡 24 GB 本地部署下，加载完整独立小模型还会挤占 MoE 专家常驻空间与 KV 上下文空间。
- **结论**：目前**无官方适配路线，不建议作为主力方案**。

### 3.4 DFlash / DFlash2（块扩散并行草拟）

- **上游现状与一手权重**：
  - **`RadixArk/Qwen4-35B-A3B-Dflash2`**：BF16 权重，约 **395,158,784（~395M）参数**，**5 层**因果 GQA draft 网络，**`block_size = 8`**（1 个 anchor + 7 个并行候选 token），从目标模型 **`[19, 23, 27, 31, 35]`** 这 5 个深层抽取隐藏状态作为条件输入。
  - **`incoai/Qwen4-35B-A3B-DFlash2`**：基于 RadixArk 版本在长上下文数据上的微调版。
  - **`emee-ai/Qwen4-35B-A3B-Dflash2`**：社区托管/变体。
  - **引擎支持**：SGLang（cookbook 与 issue 追踪中有针对 RTX 5090 / RTX PRO 6000 / Blackwell 等硬件的 `dflash2` 配方）与 TensorRT-Edge-LLM 均已支持；vLLM 通过 `Speculators` 支持通用 `dflash`/`dflash2`（`--speculative-config '{"method": "dflash", ...}'`）。**未查到** upstream `llama.cpp` 对 `Qwen4-35B-A3B-Dflash2` 的正式原生支持。
- **优势与在 Qwen4 35B-A3B 上的权衡**：
  - 优势：单次前向并行生成整个 block（7 个草稿 token），避免 MTP 的 3 次串行依赖；相比完整小模型仅 ~395M 参数，量化后体积非常小。
  - 局限与风险：
    1. 必须在目标模型前向中额外保存并融合 `[19, 23, 27, 31, 35]` 五层隐藏状态，增加显存与 kernel 修改成本；
    2. DFlash2 的满血 `block_size = 8` 在 Pyroclast 现有的 Qwen4 decode kernel 上无法直接套用（`VT = 7/8` 会发生寄存器溢出，`AGENTS.md`），需先截断至 `VT = 6`（1 anchor + 5 draft）或重写 kernel；
    3. 与 Muse Glimmer（稠密模型）不同，Qwen4 是稀疏 MoE + GDN 混合架构，树形/多分支验证会同时放大 GDN 状态快照占用与冷专家并集。

### 3.5 DSpine2（腾讯优图，`tencent/Qwen4-35B-A3B-DSpine2-b8`）与腾讯生态对比

- **腾讯推测解码两条公开技术线**：
  1. **混元 AI Infra（`Tencent/AngelSpec`、`Tencent/AngelSlim`）**：`AngelSpec`（arXiv:2607.25852）是集成在 `AngelSlim` 压缩工具链中的统一 PyTorch 训练框架，支持 MTP + TTT、EAGLE-3、DFlash 与 DFly/DFly2。其中 **DFly2**（arXiv:2611.34776）面向原生稀疏注意力模型（KV Share + Index Share）。目前 `AngelSlim` 组织下的 `DFly2` 权重主要覆盖 `Hy4-flash-DFly2-B6`、`DS-V4.1-Flash-DFly2-B6`、`GLM-5.3-Flash-DFly2-B6`，而针对 Qwen 系列在 `AngelSlim` 下主要看到 Qwen3 的 `EAGLE3` / `MTP-TTT3` / `DFly-Block8`；**面向 Qwen4-35B-A3B 的腾讯官方 checkpoint 由优图实验室以 DSpine2 路线发布**。
  2. **优图实验室（`Tencent/DSpine`，联合上海交大、厦大）**：论文 *Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding*（ICLR 2027），核心思想是在并行草拟的每一层引入门控相邻因果注入，并在迭代版本 **DSpine2** 中适配混合线性-稀疏注意力架构，已发布 `tencent/Qwen4-35B-A3B-DSpine2-b8`、`tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8`、`tencent/Qwen3.8-27B-DSpine-b16`、`tencent/Qwen3-8B-DSpine-b16`。
- **`tencent/Qwen4-35B-A3B-DSpine2-b8` 核心机制**：
  - **规格**：约 **0.6B 参数**，`block_size = 8`（1 anchor + 7 并行草拟 token），无损验证（greedy 与原模型一致）；模型卡报告整体平均接受长度 **> 4 tokens/验证步**，在 64K–128K 长上下文下仍保持高接受率。
  - **Adjacent Causal Injection（逐层相邻因果注入）**：每一层通过门控把位置 `i` 的预测特征直接注入后继位置 `i+1`，让因果依赖随网络深度展开，同时保持块内并行计算。
  - **CLSM（Complementary Linear-Sparse Memory，`zero_draft_kv`）**：专为 Qwen4 Hybrid 架构（30 层 GDN + 10 层 QSA 稀疏注意力）设计，不维护独立草稿 KV cache，直接共享目标层 QSA 稀疏 KV cache 并通过可学习门控读取 Gated DeltaNet 循环状态。
  - **SDCB（Spherical Dynamic Codebook Bridge）**：通过「固定 shortlist + 动态词表聚类」在层间传递期望 token embedding，降低 Qwen4 248,320 超大词表的层间映射开销。
  - **Causal Tail Corrector（因果尾部校正器）**：并行主干结束后，基于 anchor 与前序候选逐位重打分尾部候选，缓解并行草拟块尾断裂。
  - **生态支持**：SGLang、vLLM 原生支持，社区已有 MLX（`mlx-lm` / `SGLang-MLX` / `dspine2-mlx`）移植。
- **DMTP（`Piggy12/Qwen4-35B-A3B-dmtp`，`arXiv:2611.37561`）核心机制**：
  - **论文与作者**：*DMTP: A Better First Token for Block Drafting via MTP*（`arXiv:2611.37561`，2026 年 11 月底，Yuhao Shen 等，浙江大学与 Alibaba/Qwen 合作者），Apache 2.0 协议。
  - **解决的核心痛点**：纯并行块草拟（如 DFlash/DFlash2）在从左到右验证时，一旦**第 1 个 token** 猜错就会导致整块作废；而纯原生 MTP 虽然首 token 准确率和泛化强，但多步串行延迟随步数线性增长。
  - **协作流程**：
    1. 先由目标模型**原生 MTP** 预测关键的第 1 个草稿 token，并通过轻量 **MTP residual adapter** 将其预测隐状态注入块草拟器；
    2. 再由 **DFlash2 风格并行块草拟器**（`DFlash2DraftModel`，约 **0.4B BF16 参数 / ~0.7–0.8 GB**，`block_size = 8`，5 层 = 4 层 sliding attention + 1 层 full attention，`hidden_size = 2048`、`intermediate_size = 512`，连续 mask 模式 `mask_token_id: 248280`）基于该首 token 与 MTP 隐状态一次性并行生成其余候选 token。
  - **已报告收益**：论文称其平均接受长度与吞吐显著优于独立 DFlash / DFlash2 / 原生 MTP，长上下文场景接受长度最高提升 **+35.6%**。

- **四路核心方案横向对比（原生 MTP vs DFlash2 vs DMTP vs DSpine2-b8）**：

| 维度 | 原生 MTP（内置 `nextn`） | DFlash2（`RadixArk/Qwen4-35B-A3B-Dflash2`） | DMTP（`Piggy12/Qwen4-35B-A3B-dmtp`） | DSpine2（`tencent/Qwen4-35B-A3B-DSpine2-b8`） |
| --- | --- | --- | --- | --- |
| **参数与权重** | ~2B（主文件内置，外置 Q8_0 1.9 GiB） | ~395M（5 层 GQA，BF16） | ~0.4B（BF16 ~0.7–0.8 GB，`DFlash2DraftModel` + MTP residual adapter） | ~0.6B（BF16 ~1.2 GB） |
| **块长 / 草拟步** | 串行 `DRAFTS = 3`（Pyroclast） | `block_size = 8`（1 anchor + 7） | `block_size = 8`（1 步 MTP + 并行尾块） | `block_size = 8`（1 anchor + 7） |
| **首 token 与块内因果** | 原生 4 流表示逐 token 串行，首 token 准但多步慢 | 主干并行预测，靠局部短动态卷积与低秩 path selector 补救 | **MTP 锚定首 token + residual 注入**，其余由并行块草拟一次提出 | **Adjacent Causal Injection + SDCB** 逐层注入前驱特征 + **Causal Tail Corrector** 顺序校正块尾 |
| **KV / 长上下文显存** | 固定滑窗（Pyroclast `SEEN = 2048`） | 抽取目标 5 层 hidden states（`[19, 23, 27, 31, 35]`），需维护自身 KV / 滑窗 | 4 层 sliding + 1 层 full attention（自身轻量 KV），复用目标原生 MTP | **CLSM（`zero_draft_kv`）** 直接复用 Qwen4 QSA 稀疏 KV 与 GDN 线性状态，零额外草稿 KV |
| **接受长度（AL）参考** | **2.50–2.76**（`DSpine2-b8` 模型卡同基线） | **~4.66**（greedy 多集均值；GSM8K ~5.8，MT-Bench ~3.0） | 论文称较 DFlash/DFlash2/MTP 显著更高（长上下文最高 **+35.6%**） | **4.02–4.74**（64K–128K 最高 **5.12**；SpecDiag: Code/SWE `4.43–4.56`、RAG/Chat `4.14–4.24`、Agent `3.84`、Math `3.60`） |
| **已公开吞吐 / 加速比**（不可跨硬件直比） | Pyroclast RX 7900 XTX（MTP+Lookup）：4-bit BetterBench **297.9 tok/s**、编码 **376 / 459 tok/s**；GSQ-RCO **133 → 190–290 tok/s** | Apple M5 Pro MLX/Splash 均 **216.1 tok/s**（128K 峰 **247.4 tok/s**，**2.56×**）；双 RTX 3090 llama.cpp ~**300 tok/s/卡**（合计 ~**596 tok/s**） | 暂无公开同硬件端到端 `tok/s` 横评（见 5.3 节） | SGLang GPU 最高 **3.15×**；Apple M5 Max MLX（`dspine2-mlx`）：代码编辑 `135 → 279 tok/s`（**2.1×**）、数学 `227 tok/s`（**1.7×**）、写代码 `209 tok/s`（**1.5×**）、26K prompt `169 tok/s`（**1.5×**） |
| **引擎接入复杂度** | 低（已内置/成熟） | 中（抽取目标隐藏层 taps + 5 层标准 GQA） | 中（1 步串行 MTP + 5 层 DFlash2 + residual adapter；无需透传 QSA/GDN） | 高（每层注入 + 尾部校正定制算子，**强耦合目标层 QSA KV 与 GDN 状态**） |

> 口径说明：上述各行 AL 与 `tok/s` 来自各自模型卡、论文或社区实测，硬件、推理引擎与评测集均不相同，不能跨行直接比绝对 `tok/s`；目前公开一手来源中**未查到**同一硬件与评测集下 `DMTP`、`DSpine2-b8` 与 `DFlash2` 的三方直接横评。

### 3.6 EAGLE / EAGLE-3 / EAGLE-4、Medusa 与其他专用 Drafter

- **EAGLE / EAGLE-3 / EAGLE-4**：
  - 检索中存在关于 EAGLE-4 的通用技术介绍，但**未查到一手公开来源**证实 Hugging Face 上已有面向 `Qwen/Qwen4-35B-A3B` 的官方或已验证 EAGLE / EAGLE-3 / EAGLE-4 权重，也未查到 vLLM/SGLang/llama.cpp 针对 Qwen4 EAGLE 的官方配方。
- **Medusa**：
  - **未查到一手公开来源**证实存在面向 `Qwen/Qwen4-35B-A3B` 的 Medusa 权重或引擎配方；由于原生 MTP 已经内置于模型并深度融合 4 流表示，独立 Medusa 头的边际价值有限。
- **LookAtMyQuant 专用 Drafter**：
  - `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter`（~51.9 MB 4-bit），仅用于 `lamq`（MLX/CUDA）专用量化包，来源摘要报告 ~1.87 tokens/verify step，不通用 GGUF/Pyroclast。

### 3.7 组合策略（Hybrid Drafting）

- **Pyroclast 当前已在运行「Lookup + MTP」双轨组合**：
  - 在 `src/engine.rs` `generate()` 中，每轮先查询 `Lookup`（`said` + 去行号 `ready`）；若命中置信度 `> 0.8`，优先用 `Lookup` 整段复制（并调用 `draft_catch_up` 让 MTP 追赶 KV，不丢失后续衔接能力）；否则由 MTP 逐个草拟最多 3 个 token（带 `trust` 与 `rest` 自适应保护）。
- **上游与理论可扩展组合**：
  - **Suffix Tree + MTP**：将 `Lookup` 升级为支持跨请求语料/频次树与动态长度的 Suffix Decoding，低成本增强 Agent 多轮工具调用、模板化 JSON 与大型代码库编辑命中率。
  - **CodeMTP 替换通用 MTP**：不改引擎逻辑，直接通过 `--draft` 挂载编码微调后的 `Qwen4-35B-A3B-MTP-coding-BF16.gguf`（需验证格式与前缀），实现无风险的代码加速。
  - **N-gram/Lookup + DFlash2**：在高显存 GPU（所有专家常驻 VRAM、无需 CPU offload）下可考虑替代 MTP，但在 24 GB 卡上受制于 `VT = 6` 与 GDN 状态成本。

---

## 4. 在 Pyroclast 中的现状、限制与可扩展方向

### 4.1 现状与已测基准数据

在 Pyroclast（`src/qwen4/graph.rs`、`docs/benchmarks/qwen4.md`、`docs/MODELS.md`）上，Qwen4 35B-A3B 的投机解码表现如下（RX 7900 XTX 24 GB、Ryzen 9 9950X3D、96 GB RAM、Windows 11、ROCm 10.2）：

| 模型变体 | 测试场景 | 写入速度 | 备注 / 投机解码详情 | 来源 |
| --- | --- | ---: | --- | --- |
| Qwen4 35B-A3B `UD-Q4_K_XL` | BetterBench `--quick`（加权平均，temp 0.7） | **297.9 tok/s** | 对 Avalon `156.8 tok/s`（**1.90x**）；内置 MTP + Lookup + `src/source.rs` | `docs/benchmarks/qwen4.md` |
| Qwen4 35B-A3B `UD-Q8_K_XL` | BetterBench `--quick`（加权平均，temp 0.7） | **203.4 tok/s** | 对 Avalon `122.5 tok/s`（**1.66x**）；外置 Q8_0 MTP (1.9 GiB) + Lookup | `docs/benchmarks/qwen4.md` |
| Qwen4 35B-A3B `UD-Q3_K_XL` | BetterBench `--quick`（加权平均，temp 0.7） | **305.2 tok/s** | 对 Avalon `169.4 tok/s`（**1.80x**）；内置 MTP + Lookup | `docs/benchmarks/qwen4.md` |
| Qwen4 35B-A3B `GSQ-RCO IQ3_XXS` | `bench`（Linux RX 7900 XTX / 32 GB RAM，PLE 在 NVMe SSD） | **190–290 tok/s** | 无猜词 `133 tok/s`（表在 RAM `135–136`）；71–86% 猜测命中 | `docs/MODELS.md` |
| Qwen4 `UD-Q4_K_XL` | 编码 6 任务综合 / 聊天写完整文件 | **376 / 459 tok/s** | 相比 `0.5.3`（`312 / 335`）分别 **+20% / +37%**（去行号 Lookup + `VT` 4→6） | `docs/bench-results/2026-12-23-copies/README.md` |
| Qwen4 `UD-Q8_K_XL` | 编码 6 任务综合 / 聊天写完整文件 | **237 / 279 tok/s** | 相比 `0.5.3`（`205 / 217`）分别 **+16% / +29%** | `docs/bench-results/2026-12-23-copies/README.md` |

### 4.2 对比：为何稠密 Muse Glimmer 1.5 30B 用 DFlash2 15-token 树形草拟，而 Qwen4 用线性链 MTP + Lookup

| 维度 | Qwen4 35B-A3B（`src/qwen4/`） | Muse Glimmer 1.5 30B（`src/muse/`） |
| --- | --- | --- |
| 模型类型与驻留 | **稀疏 MoE**（35B 总参 / 3B 激活），部分专家驻留 RAM/SSD，需 CPU/GPU 协同 | **稠密 Dense**（30B 全激活），整模型全驻留 VRAM（无专家换入） |
| 投机方法 | **原生 MTP**（1 层 `nextn`，串行 `DRAFTS = 3`）+ **Lookup**（`src/source.rs` 去行号） | **DFlash2**（5 层并行块扩散，`BLOCK = 16` = 1 anchor + 15 draft）+ **Lookup**（`copy = 15`） |
| 验证拓扑 | **纯线性链**，无分支 | **动态树形分支**（`Tree::of`, `way: [u64; 16]`, `depth: [u8; 16]`, `selector_top_k = 16`, `FLAT = 0.7`, `LEAST = 0.02`） |
| 单 pass 最大 token | `VT = 6`（＜22 GiB 卡 `4`；7/8 会寄存器溢出） | `WIDEST = 16`（自适应在 `NARROW = 8` 与 `16` 间按 `Pace` 切换） |
| 状态回滚成本 | **高**：30 层 GDN 循环状态，单份 `STATE ≈ 63.09 MiB`（7 份 ≈ 441.6 MiB） | **低**：3/4 层为 2,048 滑窗 KV ring，接受分支后用 `m_move` 重排 KV 槽位即可 |
| 验证额外 token 的带宽代价 | **较高**：多 token 路由专家取并集，冷缺失增加 | **极低**：稠密权重只读一次 |
| 代码场景 `0.5.3 → 0.5.4` 整文件复制提速 | 4-bit `335 → 459 (+37%)`；8-bit `217 → 279 (+29%)` | INT4 `306 → 426 (+39%)`（BetterBench 4-bit 均速 `165.1 tok/s`, 3-bit `240.3 tok/s`） |
| 源码来源 | `src/qwen4/graph.rs`, `src/engine.rs` | `src/muse/draft.rs`, `src/muse/engine.rs`, `docs/HOW-IT-WORKS.md`, `docs/benchmarks/muse.md` |

### 4.3 Pyroclast 中当前的具体限制

1. **MTP 输出词表被截断为 `SHORT = 32,768`**：高频词命中好，但超出该范围的生僻标识符、特定符号和低频多语言 token 永远无法由 MTP 提出（`src/qwen4/graph.rs`）。
2. **`VT = 6` 硬上限（＜22 GiB 卡为 4）**：既限制了长代码 Lookup 的单步复制长度（即使 CLI 默认 `--copy 7`，实际仍被 `widest() - 1` 钳制在 5 或 3），也限制了若引入 DFlash2 时能否发挥其 `block_size = 8` 的完整优势。
3. **MTP 冷专家直接跳过**：在 Qwen4 35B-A3B 上，`draft_step` 对未命中显存的草稿专家直接跳过（不走 `d_route_share` 也不回调 CPU，`src/qwen4/graph.rs`），当 VRAM 紧张或刚切换话题时，MTP 接受率会下滑。
4. **`--kv` 量化与 `--kv-spill` 下禁用多槽位共享**：`shares()` 仅在 `f16` 且非 spill 时返回 `true`，并发 `--slots > 1` 会退化为轮流单独生成。
5. **MTP 自动发现仅支持 `mtp-` 前缀**：社区微调头若命名如 `Qwen4-35B-A3B-MTP-coding-BF16.gguf`（不以 `mtp-` 开头），需手动 `--draft FILE` 传入（`src/main.rs`）。

### 4.4 可扩展方向（按工程性价比排序）

1. **验证并兼容社区领域微调 MTP（如 CodeMTP）**：零 kernel 改动，只需验证 `beanscrack/Qwen4-35B-A3B-NVFP4-GGUF` 中的 `Qwen4-35B-A3B-MTP-coding-BF16.gguf` 通过 `--draft` 加载后的接受率与 `same` 准确性（可选扩展 `src/main.rs` 文件名匹配规则以支持 `*-MTP-*.gguf`）。
2. **增强 `Lookup` 为轻量 Suffix / 跨轮语料缓存（含 JSON 转义兼容）**：
   - 借鉴 Suffix Decoding 思路，保留轻量频次统计并支持跨轮/多文件工具返回结果索引（尤其在长会话、代码库反复编辑时）；
   - 注意 `src/source.rs` 当前仅在 `Family::Tekken` 下写入 JSON 转义副本（`calls_in_json = tk.family == Family::Tekken`），若 Qwen4 的工具调用参数内存在大量转义代码，可实测是否值得对 Qwen4 也开启（需确认不增加 TTFT）。
3. **评估 `DRAFTS = 3 → 4/5` 或动态放宽 `Lookup` 复制上限（配合 register-spill 检查）**：
   - 在 `VT = 6` 已存在的现状下，MTP 最多猜 3 个、但 `Lookup` 可猜 5 个；可在代码/数学任务上用 `pyroclast tune --set guess --to 3,4,5` 实测 `DRAFTS > 3` 是否提升吞吐而不拖慢 `pace`。
   - 若未来尝试突破 `VT = 6`，必须同步重构 decode kernel 寄存器使用，并以 `llvm-readelf --notes` 确保 `.vgpr_spill_count: 0`（`AGENTS.md`）。
4. **实验性接入 `DFlash2`、`DMTP` 或 `DSpine2`（截取 block ≤ 6 线性链验证）**：
   - 在高显存/全专家驻留或 `3-bit` / `GSQ-RCO` 模型（全部 10,240 专家可驻留 24 GB 卡）上，若解决 `[19, 23, 27, 31, 35]` 5 层隐藏状态抽取与 5 层草拟 kernel，**线性链版 DFlash2（1 anchor + 5 draft）** 有望替代串行 3-step MTP，规避 GDN 树形状态开销的同时获得更高并行草拟吞吐。
   - **`Piggy12/Qwen4-35B-A3B-dmtp`（DMTP）** 对 Pyroclast 尤其值得关注：Pyroclast 已经具备 Qwen4 原生 MTP（`blk.40.nextn.*`）路径和 `src/muse/draft.rs` 中的 `DFlash2` 实现模式，但接入仍需：新增 5 层 DFlash2 草拟 pass 与轻量 MTP residual adapter、每轮承担「1 步串行 MTP + 1 次并行块草拟」两段开销，并同样受限于 `VT = 6` 寄存器溢出上限（除非重构 Qwen4 decode kernel 以支持 `VT = 8`）。
   - 若进一步考虑 **`tencent/Qwen4-35B-A3B-DSpine2-b8`**：除了同样受限于 `VT = 6` 的寄存器溢出上限（无法直接跑满 `b8` 的 1+7）之外，还需额外改造引擎以将目标层 QSA 稀疏 KV cache 与 GDN 循环状态透传给 drafter（用于 CLSM），并新增 Adjacent Causal Injection、SDCB 与 Causal Tail Corrector 的自定义 HIP kernel，接口改造量明显大于 DFlash2 与 DMTP。
5. **动态 `SHORT` 或双段 LM head 探索**：若 profile 显示 MTP 的 32K 输出头仍有余量，可测试增大 `SHORT` 对生僻代码标识符/中文接受率的收益与带宽代价。

---

## 5. 参考一手来源清单

### 5.1 Pyroclast 仓库源码与实测文档

- [`src/qwen4/sizes.rs`](file:///home/klchen/open/Pyroclast/src/qwen4/sizes.rs)（L1–L25）：Qwen4 35B-A3B 架构常量（`BLOCKS = 40`、`ATTN = 10`、`H = 2048`、`M = 512`、`LOW = 256`、`EXPERTS = 256`、`KX = 8`、`AH = 16`、`HV = 32`、`PLE_W = 128`、`PLE_ROWS = 160003584`）
- [`src/qwen4/mod.rs`](file:///home/klchen/open/Pyroclast/src/qwen4/mod.rs)（L1–L19）：`qwen4::engine` 由 `../engine.rs` 与 `graph.rs` 组合编译
- [`src/qwen4/model.rs`](file:///home/klchen/open/Pyroclast/src/qwen4/model.rs)：`rows_of`（PLE 16 行哈希）、`Draft` 结构体、`Draft::load`（L831–L852，加载 `blk.40.nextn.*`，跳过 indexer）、`as_q8` / `nearest`（草稿头量化舍入规则）、`ple_table_bytes` 单元测试（L968–L980，表字节数）
- [`src/qwen4/graph.rs`](file:///home/klchen/open/Pyroclast/src/qwen4/graph.rs)：`VT = 6`、`DRAFTS = 3`、`SEEN = 2048`、`SHORT = 32768`、`RING = VT + 1`、`FEW_STATES = 5`、`ROOMY = 22 << 30`、`CONV`/`SSM`/`PAST`/`STATE`、`Near`（SSD 表异步预取 `soon`）、`shares()`、`draft_step`、`draft`、`draft_catch_up`、`prompt_pairs`
- [`src/engine.rs`](file:///home/klchen/open/Pyroclast/src/engine.rs)：`Lookup` 与 `Runs`（8 桶接受率与 3-token 哈希链）、`Pays`（多槽位 `--slots` 自适应猜词策略）、`CROWD = 6`、`SURE = 0.75`、`uniform(seed, pos)`（确定性采样）、`generate()` 主投机循环与 `rest = 60` 冷却机制、`most = copy.clamp(guess.min(DRAFTS), widest() - 1)`、`Cache::idlest`（草稿专家最后驱逐）
- [`src/source.rs`](file:///home/klchen/open/Pyroclast/src/source.rs)（L1–L79）：`LINES = 3`、`numbered`、`files`、`prepared`（仅 `Family::Tekken` 生成 JSON 转义副本）、`Sources::of`
- [`src/main.rs`](file:///home/klchen/open/Pyroclast/src/main.rs)：`--draft DIR|off`、`--guess 3`、`--copy`、`--bar`、`--table auto|ram|disk`、`--ple`、`--kv`、`mtp-` 前缀发现逻辑、`same` / `check` 验证命令
- [`src/muse/draft.rs`](file:///home/klchen/open/Pyroclast/src/muse/draft.rs)（L1–L77）：Muse Glimmer 1.5 30B DFlash2 权重定义（`BLOCK = 16`、`TAPS = [2, 14, 26, 38, 50]`、5 层、`RANK = 256`、`selector_top_k = 16`）
- [`src/muse/engine.rs`](file:///home/klchen/open/Pyroclast/src/muse/engine.rs)：`WIDEST = 16`、`NARROW = 8`、`Tree::of`、`Pace`、`sketch`、`grow`、`settle`（`m_move` 重排滑窗 KV）、`verify_tree`、`generate`
- [`AGENTS.md`](file:///home/klchen/open/Pyroclast/AGENTS.md)：`VT = 6` 与 7/8 寄存器溢出说明、`FEW_STATES` 省 130 MB、`d_route_share` 逐位一致规则、`step_by_step` 与 SSD 表规则
- [`docs/MODELS.md`](file:///home/klchen/open/Pyroclast/docs/MODELS.md)：Qwen4 各量化文件尺寸、MTP 打包方式（内置 vs 外置）、PLE 表大小、GSQ-RCO 实测速度（133 vs 190–290 tok/s，71–86% 命中）
- [`docs/HOW-IT-WORKS.md`](file:///home/klchen/open/Pyroclast/docs/HOW-IT-WORKS.md)：Pyroclast MoE vs Dense（Muse Glimmer）投机解码设计对比与无损原则
- [`docs/BENCHMARKS.md`](file:///home/klchen/open/Pyroclast/docs/BENCHMARKS.md)、[`docs/benchmarks/qwen4.md`](file:///home/klchen/open/Pyroclast/docs/benchmarks/qwen4.md)、[`docs/benchmarks/muse.md`](file:///home/klchen/open/Pyroclast/docs/benchmarks/muse.md)：BetterBench `--quick` 汇总数据
- [`docs/bench-results/2026-12-23-copies/README.md`](file:///home/klchen/open/Pyroclast/docs/bench-results/2026-12-23-copies/README.md)：`0.5.3 → 0.5.4 / 0.5.5` 代码去行号 Lookup 与 Qwen4 `VT = 6` 实测对照

### 5.2 上游官方与社区公开来源

- `Qwen/Qwen4-35B-A3B`（Hugging Face 官方仓库，引自 `docs/MODELS.md` 与 `search_web`）：<https://huggingface.co/Qwen/Qwen4-35B-A3B>
- `unsloth/Qwen4-35B-A3B-GGUF`（GGUF 主量化与 `MTP/` 独立头文件列表 `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`BF16`，引自 `docs/MODELS.md` 与 `search_web`）：<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>
- `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`（引自 `docs/MODELS.md`）：<https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF>
- `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`（引自 `docs/MODELS.md`）：<https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>
- `RadixArk/Qwen4-35B-A3B-Dflash2`（DFlash2 draft checkpoint：~395M 参数、5 层、`block_size = 8`、taps `[19, 23, 27, 31, 35]`，引自 `search_web`）：<https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>
- `incoai/Qwen4-35B-A3B-DFlash2`（长上下文微调 DFlash2 变体，引自 `search_web`）：<https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2>
- `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter`（~51.9 MB 专用 4-bit drafter，引自 `search_web`）：<https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter>
- `tencent/Qwen4-35B-A3B-DSpine2-b8`（DSpine2 官方 checkpoint：~0.6B、`b8`、CLSM/SDCB/Causal Tail Corrector，引自 `search_web`）：<https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8>
- `Tencent/DSpine`（DSpine / DSpine2 官方仓库，引自 `search_web`）：<https://github.com/Tencent/DSpine>
- Hugging Face Tencent DSpine 合集（引自 `search_web`）：<https://huggingface.co/collections/tencent/dspine-6ad1c6ee3ad2f3f5df6577dd>
- `Tencent/AngelSpec`（混元 AI Infra 统一投机解码训练框架，论文 `arXiv:2607.25852`，引自 `search_web`）：<https://github.com/Tencent/AngelSpec>
- `Tencent/AngelSlim`（模型压缩工具链，集成 AngelSpec，引自 `search_web`）：<https://github.com/Tencent/AngelSlim>
- Hugging Face `AngelSlim` 组织（含 Qwen3 EAGLE3/MTP/DFly 与 Hy4/DS-V4.1/GLM-5.3 DFly2 权重，引自 `search_web`）：<https://huggingface.co/AngelSlim>
- `Piggy12/Qwen4-35B-A3B-dmtp`（DMTP checkpoint：Apache 2.0，~0.4B BF16，`DFlash2DraftModel`，`block_size = 8`，5 层 = 4 sliding + 1 full，引自 `search_web`）：<https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp>
- 腾讯系与 DMTP 论文标识（引自 `search_web`）：`arXiv:2607.25852`（*AngelSpec: Towards Real-World High Performance Inference with Speculative Decoding*）、`arXiv:2611.34776`（*DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity*）、`arXiv:2611.37561`（*DMTP: A Better First Token for Block Drafting via MTP*）、*Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding*（DSpine, ICLR 2027）
- 本次 `search_web` 命中并引用其摘要结论的其余上游项目/仓库名（未捏造子路径 URL）：
  - `emee-ai/Qwen4-35B-A3B-Dflash2`（Hugging Face）
  - `beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP`、`beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`（含 `Qwen4-35B-A3B-MTP-coding-BF16.gguf`，Hugging Face）
  - `mlx-community/Qwen4-35B-A3B-*-mtp`、`youssofal/MTPLX`、`jundot/omlx`（MLX 生态 MTP 适配）
  - `vLLM` 官方文档/博客（`--speculative-config` 支持 `mtp`、`dflash`、`ngram`、`suffix`；`arctic-inference`）
  - `sgl-project/sglang`（GitHub，Qwen4-35B-A3B MTP/`NEXTN` 与 DFlash2 配方）
  - `ggml-org/llama.cpp`（GitHub，`qwen4exp`、`--spec-type draft-mtp`、`llama_set_embeddings_nextn`、`ngram`/`ngram-map`/`ngram-mod`）
  - `TensorRT-Edge-LLM`（GitHub/文档摘要，支持 Qwen4-35B-A3B MTP 与 DFlash2/DDTree 配置）
  - Snowflake `Arctic Inference`（Suffix Decoding 方法来源）

### 5.3 明确标注「未查到一手公开来源 / 暂无官方支持」的项目

1. **Qwen4 同代 2B / 4B / 8B / 9B 小模型**：公开资料未见此类尺寸（属 Qwen3.5 系列），暂无官方同代小模型 draft 路线。
2. **Qwen4-35B-A3B 的 EAGLE / EAGLE-3 / EAGLE-4 权重与官方引擎配方**：未查到 Hugging Face 公开已验证权重。
3. **Qwen4-35B-A3B 的 Medusa 权重与官方引擎配方**：未查到 Hugging Face 公开已验证权重。
4. **Qwen4-35B-A3B 专用 Suffix Decoding 官方基准/配方**：虽 vLLM 通用支持 `method: "suffix"`，但未查到针对 Qwen4-35B-A3B 的官方实测或推荐配方。
5. **upstream `llama.cpp` 对 `Qwen4-35B-A3B-Dflash2` 的正式原生支持**：未查到已合入支持。
6. **在 Pyroclast 上对 `beanscrack/Qwen4-35B-A3B-NVFP4-GGUF` CodeMTP 头文件的实测数据**：本次环境无法运行模型/命令，未实测。
7. **同一硬件、同一引擎与同一评测集下 `DMTP`、`DSpine2-b8` 与 `DFlash2` 的端到端 `tok/s` 直接横评**：公开一手来源中暂未查到三方同口径对照数据。
