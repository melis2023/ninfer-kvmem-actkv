# 召回原理与 KVMem 机制

> 适用范围：本仓库 `backends/ninfer` 后端 + `kvmem/` 公共库（`b64573b9a` 基线）。
> 相关文档：[400K LongMemEval STQ 召回测试](longmem-400k-stq.md) ·
> [architecture.md](architecture.md) · [active-kv-tiering.md](active-kv-tiering.md) ·
> [kvmem-actkv-lrfu-20261020.md](kvmem-actkv-lrfu-20261020.md) ·
> [kvmem-layer-wise-scoring-20261022.md](kvmem-layer-wise-scoring-20261022.md)

## 1. 要解决的问题

标准全注意力需要把整个上下文的 K/V 留在 GPU，显存随上下文长度线性增长：200K～500K
上下文在 16G 卡上放不下全量 KV。

KVMem 把**历史全量 KV** 与**当前注意力工作集**拆开：

- 历史全量 K/V 按页归档在 Host RAM（可选 SSD 层）；
- GPU 只保留固定大小的窗口：`budget`（记作 B）个选中的历史页 + `gen_reserve`（记作 R）
  个生成/工作区；
- 每次新 query 到达时，用页级轻量索引（每页 K 均值）给全部历史页打分，选出 B 个最相关
  的页换入 GPU，其余页换出；
- full-attention 层只对选中的历史页 + 尾页/生成区做注意力，原始 RoPE 位置保持不变
  （不压缩位置、不重算 RoPE）。

因此逻辑上下文可以开到 `--max-context 512000`，而 GPU KV 只随 `B + R` 增长，不随上下文
增长。代价是注意力只看得到检索到的页，召回质量由下文第 4 节的评分与保留策略决定。
DeltaNet / Gated DeltaNet 等递归层与 sliding-window 层不参与分页，仍按各自的 O(1) 状态
或滑动窗口工作。

## 2. 页与窗口模型

- **页大小 64 tokens**（`block_tokens = 64`）。页是所有 full-attention 层 K/V 与统计量的
  聚合单位。不满 64 的尾页单独处理，不参与页级排名。
- **设备窗口 = B + R**（`KvmemOptions::device_tokens()`）：
  - `--kvmem-budget`：选中历史页预算 B（64 对齐；正数即启用 KVMem）。
  - `--kvmem-gen-reserve`：生成与 prompt 尾部工作区 R（64 对齐）。prompt 最后一个 chunk
    与生成的新 token 写在这里。
- **固定保留带**（先于检索排名占用 B）：
  - **sink**：开头 `sink_blocks` 页，默认 `--kvmem-sink-tokens 0` → 至少 1 页
    （64 tokens）。开启 `--kvmem-keep` 时还会额外把 `[0, first_user)` 的实际结构页作为
    mandatory 页保留（dynamic sink，上限 10% B）。
  - **recent**：最新 `recent_blocks` 页，默认 `--kvmem-recent-tokens 64` → 1 页。Muse
    Glimmer 在 DFlash2 下调时会把 recent 提升到 draft ring 的大小并对齐 64（例如
    2048 tokens = 32 页，见 `muse_glimmer_core.cpp`）。
- 选中的历史页在生成期间被 **pin**，不会因为新 token 写入而被 recency 驱逐；生成只消耗
  R。R 用满时进入 decode pressure（§5）。
- full-attention 层共享同一组选中页 ID（全局选择）。页槽位编号与原 RoPE 位置相互独立。

## 3. 单轮请求的数据流

1. **写入/统计**：prefill 分 chunk 写入 K/V；每填满一页，记录该页每层每 KV head 的 K
   均值（mean-K）。页统计在 Host 侧 `RawKvStore` 中维护，与页数线性增长，远小于全量 K/V。
2. **确定 query 范围**：默认取最后一条 user 消息的尾部，最多 `--kvmem-query-max-tokens`
   （默认 512）tokens，与 llama.cpp 的做法对齐；`--kvmem-query-source auto|user|action`
   默认 `auto`（工具续写存在 action span 时使用 action 参数，否则用 user）。
   取这段 token 的 Q 行（RMSNorm 后、RoPE 前）。
3. **打分**（§4）：用页 mean-K 与 query Q 计算每个历史页的分数，再叠加图传播 / 邻域平滑 /
   lexical / LRFU 等策略。
4. **选页**（§4.8）：固定 sink/recent 与 mandatory 页（keep、lexical、当前图片 media、
   query replay 必需页等）先占位；其余预算按分数从高到低填充到 B。
5. **换页**：`KvMemStore` 产出 `WorkingSetPlan` / diff（stage-in / stage-out）；只搬运
   变化的页，仍在 GPU 的选中页原地复用。搬运的是原位置、原格式的打包 KV，直接 memcpy，
   不反量化、不重新 RoPE。
6. **注意力**：full-attention 层只 attend 选中页 + 尾页/生成区；输出写入 R 区。
7. **生成**：新 token 的 KV 写入 R；新填满的页同样累计 mean-K，供后续重选/decode 刷新
   使用。生成到压力边界时按 §5 处理。

## 4. 召回打分

### 4.1 Mean-K 页索引

每页、每个 full-attention 层、每个 KV head 保存一个 K 均值向量（RMSNorm 后、RoPE 前累加，
整页完成后定稿）。索引只保存页均值：打分时读每页均值和少量 query Q 行，不需要扫描全部
历史 token 的 K/V，成本只与历史页数近似线性，GPU/Host 交互很小。

### 4.2 PageSoftmax（默认）

`--kvmem-query-scorer page-softmax`（默认）：

- 对每个 query token、每层、每个 query head：计算 Q 与该层每页 mean-K 的点积 /
  `sqrt(head_dim)`（FP16 操作数边界以对齐 GPU 数值）；
- 在候选页集合上做 softmax（`QueryScoreFrame` 决定哪些页参与：固定保留页与 keep 等
  mandatory 页不在分母中，不参与排名）；
- 把每个 query token、每层、每个 query head 的 softmax 概率累加到对应页：
  `--kvmem-score-agg mean`（默认）对 query head 与层求平均（跨 query token 求和）；
  `max` 在每个 GQA 组内取最大后按 KV head 归一化；
- 页得分 = 该页获得的注意力质量。

用 softmax 归一化而不是裸相似度，使强相关页在大量弱相关历史页中依然突出。GPU 实现
（`kvmem::PageSoftmaxCuda`）把设备存储限制在单层、logits ≤ 64 MiB，不物化全部层的
`L×T×H×B` 张量。

`--kvmem-query-scorer meanq-cosine` 是轻量备选：先对 query Q 按层求均值，再与页 mean-K
做余弦相似度（`mean_key_retrieval_scores`）。默认随之改为 `max` 聚合、LRFU 开启、
`graph_alpha=0`。

### 4.3 图传播（Qwen3.5 系列，`--kvmem-graph-alpha`）

- 从 prefill/decode 的实际 attention mass 构建页级有向图：记录页 `i` 的注意力质量流向
  哪些页 `j`（每源页保留 top-k 边，`GraphSnapshot` 带 32 MiB 预算，按 chunk 不可变封存）。
- query 打分后做**一步**传播：`output = min(raw, 0) + G(max(raw, 0))`。只把正的
  query 分数按图边质量比例重新分配 `alpha` 比例（`--kvmem-graph-alpha` 默认 0.2），另有
  相邻页（±1 block）的小权重 span 系数；负 residual 留在原页。`alpha = 0` 时严格旁路。
- 效果：与命中页强关联的页（同一事实的邻页、同会话后续/前序页）被一起拉起。只传播当前
  query 分数，**不**传播历史累积分，历史不会自我强化。
- 当前只有 Qwen3.5 执行器接入图传播；Muse Glimmer 执行器传入的 `alpha` 为 0。

### 4.4 LRFU 历史分（ActKV，`--kvmem-lrfu`）

位于 `kvmem/include/kvmem/lrfu.hpp` 的 `LrfuHistory`：

```
命中（score >= 本轮 top-fraction 门槛）: KS_t = λ·KS_{t-1} + score
未命中:                                KS_t = λ·KS_{t-1} + min(score, 0)
```

- 默认 `λ = 0.5`，`--kvmem-lrfu-top-frac 0.9`（分数排名前 90% 的页记完整分数；未命中页
  丢弃正分但保留负分 residual，避免把负分归零反而奖励它）。
- 本轮选页排序使用 LRFU 后的 `selection_score`；`begin_round` / `preview` / `commit`
  分离，probe 可重复而不污染历史；LRFU 状态随 checkpoint 保存与恢复（`read/write_lrfu`）。
- 效果：间歇性命中的条目在长时间不命中后仍保留部分分数，持续过时的连续命中条目会衰减；
  这是 ActKV 论文时间维度规则在页级索引上的落地（空间维度的 action-region attention
  不在当前实现内）。
- 默认：PageSoftmax 下关闭，MeanQCosine 下开启；`--kvmem-lrfu` / `--no-kvmem-lrfu`
  显式开关，`--kvmem-lrfu-lambda` / `--kvmem-lrfu-top-frac` 调整。

### 4.5 邻域平滑（Muse Glimmer）

在 Muse Glimmer 的 `apply_history_selection` 中：

```
selection_scores[i] = max(scores[i-1], scores[i], scores[i+1])
```

一个事实被切在 64-token 页边界时，相邻两页都进入候选排名，避免只选中一半。

### 4.6 混合 lexical 召回（Muse Glimmer）

短问题的 query rows 很少，PageSoftmax 可能抬不动远处页。Muse Glimmer 额外做 token
bigram 精确匹配（`choose_lexical_pages`，提交 `d1a33cf60` "hybrid lexical page recall
for KVMem selection"；用于补齐 PageSoftmax 的召回盲区，LongMemEval 400K 的 17/20 → 20/20
提升中检索侧的核心改动，详见 [longmem-400k-stq.md](longmem-400k-stq.md) 的
「从 17/20 到 20/20：改动与原理」一节）：

- 当前 query span 的相邻 token bigram 在历史各页中查找；短语在超过 `max(4, blocks/512)`
  页中出现则权重为 0（日期、样板文本不挤占内容短语）；否则权重
  `log((blocks+1)/(df+1))`。
- 每页取最强 3 个不重复 bigram 的权重之和排名，取 top 24 命中页。
- 前 2 个命中页各向左右扩展 17 页（约一个 session 的宽度），随后 8 页扩展 ±6 页，其余
  只保留命中页；总数上限 `min(96, max(16, budget/6))` 页。
- 这些页作为 mandatory 页加入（在 sink + recent 之外占用预算，也受 keep 页约束），不参与
  softmax 归一化。环境变量 `GLIMMER_LEXICAL_PAGES=0` 可关闭。

### 4.7 结构锚点（`--kvmem-keep`，别名 `--kvmem-pin-answer`）

开启后按当前 prompt 的模板结构保留关键页（总上限 70% B，保证至少 30% 给检索与 recent；
页面先由 sink/recent/mandatory 占位，再按分数补齐）：

| 结构页 | 内容 | 上限（占 B 的页数） |
|---|---|---:|
| system preamble | `[0, first_user)` 中 tools 之外的部分 | 10%（Muse 无独立 tools 区时合并计 50%） |
| tools | 工具定义区（超出时保留首尾） | 40% |
| 最近工具消息 | 最近 4 条 call/result/read（同一文件重复 Read 去重） | 8% |
| 工具错误 / 修改 / 成功 | 最近 2 条 Error、2 条 Mutation、2 条成功记录（`--kvmem-tool-recent-*`） | 各 3% / 3% / 4% |
| task query | 当前 `memory_query` 尾部 | 5% |
| first user brief | 第一条用户消息 | 3% |
| dynamic sink | `[0, first_user)` 的实际页 | 10% |

目的：压缩/换页后系统指令、工具 schema、当前任务、最近错误与修改、已成功读写的文件记录
不会被淘汰，避免 agent 反复重读文件或重复失败的工具调用（见 `docs/CHANGELOG.md` 11.3 /
11.6）。

### 4.8 选页

- 固定页（sink、recent）与 mandatory 页（keep、lexical、media 页、query replay 需要
  的前缀页）去重占位；
- 剩余预算从候选页中按分数降序填充（`pick_graph_blocks` / `pick_scored_blocks` /
  Qwen3.5 的直接 top-k 选择）；
- 选中集合与原工作集求 diff，产出 stage-in / stage-out；选页本身在 Host 端完成，不动 GPU
  数据。

## 5. 生成阶段与压力处理

- R 是生成工作区；prompt 尾部与生成 token 都写入这里，选中的历史页被 pin 住，不会因为
  生成而把本轮检索到的事实驱逐。
- 当窗口（B+R）压力达到上限时（Pressure / decode pressure）：
  - **Qwen3.5**：进入 `SelectionReason::DecodePressure` 重选。候选为当前 resident 页，
    分数来自 `AttentionFeedback::pressure_scores`——输出 token 的实际 attention 质量按
    decay（默认 0.5）累计；若输出质量全为 0 / 无记录，退回到 prefill 阶段的平均
    attention mass（mass/exposure）；
    再与固定页/结构 mandatory 页一起用 `pressure_selection` 保留到预算内。pressure 不会
    用 recency 重新打开冷历史。
  - **Muse Glimmer**：`decode_refresh` 默认开启（环境变量 `GLIMMER_DECODE_REFRESH=0` 关闭），
    在设备环中保存最近 `decode_probe_rows=64` 个生成 token 的 Q；压力边界用这些 Q 和新填满
    页的 mean-K 重新打分（`apply_history_selection(..., from_decode=true)`），跟随当前生成
    主题。未刷新时按 `keep_decode_pages`（保留结构页优先）或固定 sink+recent 压缩
    active 集。`sticky_pages` 保留最多 45% B 的本轮检索热页，防止生成把检索页全部冲掉。
- **Query replay（Qwen3.5）**：当 prompt 或 query 超出窗口时，`memory_query_probe` 判定
  需要回放，在 query 边界 checkpoint 处回退并重放 query 段，使 query 的 K/V 与统计完整
  并参与选页；`--kvmem-query-replay-max-tokens`（默认 2048）限制回放长度与设备容量，
  回放期间不执行 Pressure。这是 prompt 尾段的处理，不是 decode pressure。
- `--kvmem-recall-strategy legacy|layerwise`：默认 `legacy`。`layerwise`（浅层加权）是
  2026-10-22 的实验，实测无收益已回退，仅保留接口（见
  `docs/kvmem-layer-wise-scoring-20261022.md`）。

## 6. 存储分层

| 层 | 位置 | 预算/开关 | 内容 |
|---|---|---|---|
| GPU | 页槽池（B+R 页） | `--kvmem-budget` / `--kvmem-gen-reserve` | 选中历史页 + 生成工作区 |
| Host RAM | 原生打包 KV | `--kvmem-host-mib`（默认 16384 MiB） | 全部历史页 KV（含量化 scale）+ mean-K 统计 |
| SSD（可选） | `HostKvStorage` 文件 | `--kvmem-disk-path` + `--kvmem-disk-mib` | 溢出的历史页 |

- 页搬运为页级打包字节（GPU 原生格式）的 memcpy；不需要反量化或重新 RoPE。stage-out 的
  D2H 拷贝可与后续 prefill/decode 重叠；Host/SSD 访问经有界 CPU I/O 任务队列，不在计算
  线程阻塞。
- `--kvmem-sessions` 保留非活动会话的 Host 历史页（默认 4，1..16）；同会话多轮请求复用
  前缀缓存/快照（Muse 的 long anchor / turn closure 机制见 400K 测试记录）。
- Muse Glimmer Mean-K 当前要求单序列、单 rank、非 sealed KV、`--kvmem-selected_tokens`
  64 对齐且 ≥128、`kv_reserve_tokens` 64 对齐且 ≥64、`--kvmem-disk-mib = 0`（无 Disk
  tier），详情见 `muse_glimmer/executor.cpp` 构造检查。

## 7. 两个执行器的差异

| 项目 | Qwen3.5 系列（27B / 35B 等） | Muse Glimmer 1.5 30B |
|---|---|---|
| 页大小 | 64 tokens | 64 tokens |
| 默认打分 | PageSoftmax | PageSoftmax |
| 图传播 | 支持，默认 `graph_alpha=0.2` | 未启用（alpha=0） |
| 邻域平滑 | 否 | 是（±1 页取 max） |
| Lexical bigram 召回 | 否 | 是（默认开） |
| LRFU | 默认关，`--kvmem-lrfu` 开 | 默认关，`--kvmem-lrfu` 开 |
| 结构 keep | 支持（`--kvmem-keep`） | 支持（`--kvmem-keep`，按 Muse 模板结构） |
| decode 压力 | attention-feedback pressure 重选；prompt 尾段 query replay（≤2048 tokens） | decode refresh（最近 64 生成 Q）+ 45% sticky 热页 |
| 分页层 | 配置中的 full-attention 层 | 13 个 global full-attention 层 |
| prefill | 分 chunk；`--kvmem-query-replay-max-tokens` 重放 | 窗口化 prefill（`--kvmem-prefill-window`）+ carry 页 |

## 8. 参数速查

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kvmem-budget` | 32768（正值即启用 KVMem） | B，选中历史 tokens，64 对齐 |
| `--kvmem-gen-reserve` | 1024 | R，生成/工作区 tokens，64 对齐 |
| `--kvmem-host-mib` | 16384 | Host 归档预算 H（MiB） |
| `--kvmem-disk-path` / `--kvmem-disk-mib` | 无 / 0 | 两者同时给才启用 SSD 层 |
| `--kvmem-sessions` | 4 | 保留的非活动会话数（1..16） |
| `--kvmem-sink-tokens` | 0（至少 1 页 = 64） | 固定保留的开头 tokens |
| `--kvmem-recent-tokens` | 64 | 固定保留的末尾 tokens；Muse+DFlash2 提升到 draft ring 并对齐 |
| `--kvmem-keep` / `--kvmem-pin-answer` | 关 | 结构锚点保留（§4.7） |
| `--kvmem-query-scorer` | `page-softmax` | `page-softmax` 或 `meanq-cosine` |
| `--kvmem-score-agg` | 随 scorer（默认 `mean`） | `mean` 或 `max`（GQA 组内） |
| `--kvmem-lrfu` / `--no-kvmem-lrfu` | 随 scorer（PageSoftmax 关） | LRFU 历史分 |
| `--kvmem-lrfu-lambda` | 0.5 | 衰减 λ |
| `--kvmem-lrfu-top-frac` | 0.9 | 记正分的比例门槛 |
| `--kvmem-graph-alpha` | 随 scorer（PageSoftmax 0.2） | 图传播系数，0 关闭 |
| `--kvmem-query-max-tokens` | 512 | query span 上限 |
| `--kvmem-query-replay-max-tokens` | 2048 | query replay 上限 |
| `--kvmem-query-source` | `auto` | `auto` / `user` / `action` |
| `--kvmem-prefill-window` | 未显式指定时 serve 层取 B（内置初值 32768） | Muse 窗口化 prefill 窗口，0 为全前缀 |
| `--kvmem-recall-strategy` | `legacy` | `legacy` / `layerwise`（实验，已回退） |
| `--kvmem-tool-recent-messages` | 4 | keep 最近工具消息条数 |
| `--kvmem-tool-recent-errors/mutations/successes` | 2 / 2 / 2 | keep 最近错误/修改/成功记录条数 |
| `--kvmem-verify-transfers` | 关 | 诊断：校验搬运字节并打印日志 |

## 9. 边界与注意事项

- 召回并非 100% 精确注意力：完全落在未选中页中的事实会缺失；实际质量取决于 query 选取、
  索引与 keep 策略（400K 测试 20/20 是特定数据集与配置下的单次结果）。
- `gen_reserve` 决定窗口内能保留的生成 token 数；长生成依赖 §5 的刷新/重放机制。
- Muse 的窗口化 prefill 默认只让每个 chunk 关注最近窗口（`prefill_window`）+ 携带页
  （keep 页与热页，cap 96 页），并通过周期 probe 更新；需要全前缀精确 prefill 可设
  `--kvmem-prefill-window 0`，代价是显存/时间。
- 只对 full-attention 层分页；DeltaNet / sliding-window 层不参与，也不受 KVMem 预算控制。
- 页面统计在页写满时定稿；不足一页的 tail 与生成新区由 R 容纳，重选后成为新页。
- Layer-wise 加权打分已回退（无收益，240K 还多一次拒答），见
  `docs/kvmem-layer-wise-scoring-20261022.md`。

## 10. 上游召回增强补丁（本分支尚未合入）

以下两个补丁位于上游快照 `I:\llama\kvmem-upstream-check\backends\patches`（其 Git 基线
`ed947da`，2026-12-23），用于提升 NInfer Qwen3.5 系列的召回质量；**本分支当前尚未合入**
（`engine_options.h` 仍为 `query_max_tokens = 512`、`query_replay_max_tokens = 2048`，
`kvmem/query_policy.hpp` 仍只有 `query_replay_plan`）。本次 400K STQ 使用 Muse Glimmer
执行器，测试没有使用这些补丁，因此其结果与补丁无关；下面记录其原理供后续移植参考。

### 10.1 完整 Query + 流式 Query replay（`ninfer-query-replay.patch`）

对应文档：`I:\llama\kvmem-upstream-check\docs\ninfer-query-replay.md`
（NInfer Legacy Query replay）。适用对象：Qwen3.5 系列的 **Legacy** 策略
（PageSoftmax / MeanQCosine）；Layerwise 不执行 Legacy replay，不受这两个参数影响。
补丁依赖上游 `kvmem::streaming_query_replay_plan`（见上游
`kvmem/include/kvmem/query_policy.hpp`，与上游补丁系列一同提供）。

**补丁改了什么**

| 项目 | 本分支当前 | 上游补丁 |
|---|---|---|
| `--kvmem-query-max-tokens` 默认 | `512`（只取 Query 尾部 512 tokens） | `0`：不截断，取完整 last-user Query 打分；正数仍为尾部上限 |
| `--kvmem-query-replay-max-tokens` 默认 | `2048`（超过则拒绝 replay） | `0`：不设上限，允许完整因果后缀 replay；正数仍为上限，超限拒绝而不截断 |
| replay 准入 | `query_replay_plan`：整个 replay 必须一次放进 B+R 设备窗口（`extra = ceil(end+workspace) − ceil(restore_begin) ≤ device−history`） | `streaming_query_replay_plan`：一次放不下时，只要每次刷新至少留出一页追加 + draft workspace，就允许**跨多个 B+R 窗口流式** replay |
| replay 期间窗口刷新选页 | bounded replay 内禁止执行 Pressure（否则报错）；超过 2048 tokens 的 replay 直接被拒绝 | 每次窗口刷新都用**首遍冻结的 Query Q** 对“目前已重建的前缀”重新打分选页（`score_memory_query(..., nullptr)` → `pick_scored_blocks(..., true)`），不再依赖 resident attention-feedback Pressure |
| 统计容量 | `memory_statistics->query_columns = min(prefill_chunk, capacity, query_max_tokens)` | `min(prefill_chunk, capacity, query_max_tokens ? query_max_tokens : capacity)`，为完整 Query 的逐 token Q 预留 host 缓冲 |
| 显式上限与其余约束 | — | 模型上下文上限、B/R 物理预算、checkpoint 合法性与 draft workspace 仍强制；非法边界、超大历史视图仍拒绝 |

**召回原理**

1. **完整 Query 参与打分（query_max_tokens = 0）**：
   PageSoftmax / MeanQCosine 的页分数来自 Query 的 Q 行与每页 mean-K 的匹配。
   旧默认只保留最后一条 user 消息的最后 512 tokens 的 Q，长 user 消息（长问题、粘贴的
   文档、工具参数等）前半部分提到的实体/短语不参与打分，容易漏选对应的页。默认 0 后，
   整段 last-user Query 的所有 token/head 的 softmax 质量（或 cosine）都累加到页分，
   长查询的召回覆盖更完整。
2. **完整因果后缀 replay（query_replay_max_tokens = 0 + streaming 准入）**：
   Legacy 策略在首遍 prefill 中捕获 last-user Query 的 Q 和 query 起点的 checkpoint，
   然后回退到 query 起点重建 query 段（使 query 的 K/V 与 recurrent state 由“已经选好
   的页”重新计算，而不是保留首遍窗口化 prefill/feedback Pressure 的近似结果）。
   旧实现要求整段 replay 同时放进一个 B+R 窗口，长 query 超过设备窗口或超过 2048 tokens
   时只能放弃 replay；`streaming_query_replay_plan` 允许一次只重建一个窗口，每到一个
   窗口边界就用冻结首遍 Q 给“已重建前缀”重新选页再继续，直到完整 query 后缀重放完。
   重放的 token 会覆盖首遍对应的 KV 与 recurrent state，不复用首遍的未来 KV。
3. **冻结首遍 Q**：replay 中窗口刷新只改变可见历史页集合，不重新采样 Query 的 Q；
   同一份完整 Query 在每次刷新中作为固定的检索向量，避免“边重放边改 query 表示”的漂移，
   也保证选页目标一致。
4. **成本与取舍**：逐 token PageSoftmax 需要保留 Query 行，完整 Query 会占用更多 host
   内存；replay 对 query 后缀多做一遍 forward——文档明确写的是“提升召回质量，不是更快的
   ingestion”。上游 2026-11-13 的 256K RULER 4 例验证：3/4 exact、15/16 values（含已知
   1 值漏答），文档平均 140.55 s、逻辑 prompt 吞吐 1874.88 tok/s、问题 decode 192.91 tok/s；
   并测试了 6408 Query tokens 在 2048+1024 KV 窗口下跨窗口 replay、4 次冻结 Q 刷新，
   以及工具续写退回 resident-only Pressure（无新 user Query 时不 replay）。

### 10.2 Layerwise 唯一精确匹配锚点（`ninfer-layerwise-unique-query-anchor.patch`）

对应文档：`I:\llama\kvmem-upstream-check\docs\layerwise-recall.md`（「`--kvmem-layerwise-unique-query-anchor`」
段落）。适用对象：Qwen3.5 Layerwise 策略，默认关闭，显式加
`--kvmem-layerwise-unique-query-anchor` 开启。

**原理**

- 对长度 32～64 tokens 的纯文本 Query（`page_tokens/2 ≤ |q| ≤ 64`，无媒体），在已接受
  历史 token 上做一次有界扫描：维护长度 ≤64 的 DP 行，计算 Query 后缀与历史当前位置的
  最长连续 token 匹配（每个历史 token 至多 64 次比较；不需要历史大小的表、tokenizer 或
  解码文本）。
- 仅当历史中**恰好存在一个**最长匹配且匹配长度 ≥32 tokens 时生效（重复出现不武断选一个、
  过短不锚定）。取命中段落实际相交的至多 2 个 64-token 页，要求它们不落在 sink/recent
  保留带且能放进 `budget − sink − recent` 的剩余预算，作为 `query_pins` 强制保留。
- 它不做邻域扩展，也不改变其余页：其余候选页仍按当前层 Mean-K 分数选择；锚点只保证
  “唯一长精确匹配”的页在页均值语义分不高时也不会被漏掉，补齐短文本 Query 的词面精确
  召回。补丁附带单测覆盖：跨页唯一匹配保留 2 页、预算不足拒绝、短于 32 拒绝、重复匹配拒绝。

> 另：上游还有 `ninfer-prefill-page-lse-*.patch` 系列（Qwen prefill 复用 attention kernel
> 已算出的页 log-sum-exp 来生成/复用页统计，环境变量 `NINFER_PREFILL_PAGE_LSE_REUSE`），
> 也属于召回统计/开销侧改动，本分支同样未合入。

## 11. 相关文档

- [400K LongMemEval STQ 召回测试](longmem-400k-stq.md)
- [kvmem-actkv-lrfu-20261020.md](kvmem-actkv-lrfu-20261020.md)：ActKV LRFU 公式与 256K 验证
- [kvmem-recall-opt-20261019.md](kvmem-recall-opt-20261019.md)：召回路径优化与测量
- [active-kv-tiering.md](active-kv-tiering.md)：Host/SSD 分层与配额
- [architecture.md](architecture.md)：llama.cpp 适配器架构（P0）
- [multi-backend.md](multi-backend.md)：后端能力与启动说明
