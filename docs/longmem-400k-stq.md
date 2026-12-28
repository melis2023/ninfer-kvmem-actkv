# 400K LongMemEval STQ 召回测试

> 测试日期：2026-12-28 · 模型：Muse-Glimmer-1.5-30B OrbitQuant STQ 3.3bit
> 机制说明见 [kvmem-mechanism.md](kvmem-mechanism.md)。

## 结论

**20/20（100%）**。在约 42 万 tokens 的单一 KVMem 会话中写入 LongMemEval-S 的 4 个完整
实例（205 个 session，35 个写入轮次），再提出 20 个召回问题（4 个原始问题 + 16 个按时序
均匀分布的 detail 探针），全部通过自动校验。

| 范围 | 命中 |
|---|---:|
| 总计 | **20/20（100%）** |
| original（原始问题） | 4/4（100%） |
| detail（细节探针） | 16/16（100%） |
| deep / mid / pos2 / pos3 | 各 5/5 |

校验脚本对 original 使用精确子串（exact-substr），对 detail 使用答案重叠（overlap）。

## 模型与运行配置

- 模型：`I:\model\Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-ninferall-v4.ninfer`
- 可执行：`build-backends\ninfer\apps\ninfer-serve.exe`（本次测试时的 STQ 运行时构建）
- 启动日志：engine ready 7.9 s，weights 11.3 GiB，KV 512,000 tokens（int8），
  runtime 998.8 MiB，free 1.47 GiB
- KVMem 实际参数：`Budget 36834 -> 36800`（64 对齐），`SinkTokens 0 -> 64`；
  Host tier 12288 MiB，device window 38848 tokens（B+R）；
  `mean-k pages=575 sink=64 recent=2048 reserve=2048 lrfu=0 keep=1 prefill_window=36800`；
  `decode refresh=1 rows=64 temp_rows=8`；host mapped 3353 MiB
- 说明：`--kvmem-budget 36834` 是本次实测值，64 对齐后 36800（575 页）；当前 README 推荐
  的 `36864` 对齐后为 36864（576 页），多 1 页。

```bat
build-backends\ninfer\apps\ninfer-serve.exe ^
  I:\model\Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-ninferall-v4.ninfer ^
  --host 127.0.0.1 --port 18200 --model-id muse-glimmer ^
  --max-context 512000 --prefill-chunk 256 --kv-dtype int8 ^
  --kvmem-budget 36834 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 --kvmem-keep ^
  --embedding-residency host --device-state-slots 0 --host-kv-mib 12288 ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 --lookup-ngram 4 ^
  --temperature 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
```

驱动脚本设置了 `GLIMMER_AUDIT_PAGES=1`（打印选页/页数诊断，不改变选页逻辑），并移除了
`GLIMMER_DFLASH_SHORTLIST`。

## 数据与测试方法

- 数据：`I:\llama\LongMemEval\data\longmemeval_s_cleaned.json`，取 idx `0,1,2,3`
  （四个约 100K tokens 的 `single-session-user` 实例，全部完整写入、无截断）：

| idx | question_id | sessions | 估算 tokens（tiktoken o200k） | 写入完成轮次 | 完成时 server prompt tokens |
|---:|---|---:|---:|---:|---:|
| 0 | `e47becba` | 53 | 102,050 | 9 | 109,470 |
| 1 | `118b2229` | 45 | 101,413 | 18 | 218,264 |
| 2 | `51a45a95` | 50 | 103,180 | 26 | 315,253 |
| 3 | `58bf7951` | 57 | 103,008 | 35 | 420,821 |
| 合计 | — | **205** | **409,651** | 35 | **420,821** |

- 写入阶段：`longmem-400k.py --idxs 0,1,2,3 --target-tokens 400000 --fit-slack 0.10
  --batch-tokens 12000 --write-tokens 1 --max-server-tokens 504000 --num-questions 20`。
  规划预算 440,000（400K × 1.10 slack），确保 tiktoken 低估不会截断第 4 个实例；每轮追加
  约 12,000 tokens 历史 + 一句 "Reply exactly: OK."，`max_tokens=1`。共 35 轮、
  `write_stopped_early=false`，最终 server prompt_tokens 420,821。
- 召回问题：20 题，每实例 1 个原始问题 + 4 个 detail 探针（在 session 序列上均匀取点，
  引用某条 user 发言片段问 "What exactly did the user say about this topic?"），标签前缀
  分别为 `deep`（idx 0）、`mid`（idx 1）、`pos2`（idx 2）、`pos3`（idx 3）。
  每题发送 system prompt + 全部 2,216 条历史消息 + 该问题；`temperature 0`、
  `reasoning_effort=none`、`max_tokens=1024`。
- 校验：`LongMemEval/verify_recall_500k.py`。

## 结果明细

### 质量

| 位置 | original | detail | 小计 |
|---|---:|---:|---:|
| deep | 1/1 | 4/4 | 5/5 |
| mid | 1/1 | 4/4 | 5/5 |
| pos2 | 1/1 | 4/4 | 5/5 |
| pos3 | 1/1 | 4/4 | 5/5 |
| **合计** | **4/4** | **16/16** | **20/20** |

原始问题代表性回答：

| 标签 | 问题 | 回答关键内容 | 校验 |
|---|---|---|---|
| deep-original | What degree did I graduate with? | Bachelor's degree in Business Administration（University of Michigan, 2012） | exact-substr |
| mid-original | How long is my daily commute to work? | 45 minutes each way | exact-substr |
| pos2-original | Where did I redeem a $5 coupon on coffee creamer? | last Sunday（Target Cartwheel/邮箱优惠券） | exact-substr |
| pos3-original | What play did I attend at the local community theater? | The Glass Menagerie | exact-substr |

16 个 detail 探针全部以 overlap 判定通过（覆盖各实例开头、1/4、中点、3/4 与尾部附近的
session）。

### 时延与缓存

- 写入阶段：35 轮共 **376 s**（脚本 `Write done` 计时），平均约 1.1k prompt tok/s；
  最后三轮（round 33/34/35）分别 353.6 s / 366.0 s / 375.7 s 到达 400,099 / 412,454 /
  420,821 tokens。每轮请求耗时约 7～12 s。
- 召回阶段：20 题 `prompt_tokens` 420,879～420,901，单题 `elapsed_s` 合计 **418.9 s**
  （脚本 `total_elapsed_s = 794.2 s`，其中写入 376 s）：
  - **18 题**命中 420,608-token **long anchor**（cache 99.9%），TTFT 2.7～2.8 s，
    总时延 2.9～5.7 s；decode 速度 41～114 tok/s（短输出、投机采样接受率波动）。
  - 第 1 个原始问题（`deep-original`）命中 420,812-token turn closure（100%），TTFT 1.8 s，
    总时延 2.2 s（输出 24 tokens）。
  - 唯一未命中缓存的请求是 `deep-detail-1`：prompt 420,888，cache 206（0.0%，
    shared prefix），触发一次全量 420K prefill：TTFT **5m24.2s**（总 326.4 s，
    1.30k prompt tok/s，输出 179 tokens，decode 137.1 tok/s）。该题之后其余 18 题全部
    复用新的 long anchor。

### KVMem 运行观察

- 页与选择：完整页共 6,576 个（`frontier=420889..420895` 区间，64 tokens/页）；每次
  selection 选中 575 页（= 36800 / 64），`has0=1`（页 0 始终保留）；
  query 范围是最后 user 消息（`query=[420816,57..70)` 等，57～70 rows）。
- Lexical 召回：每次 recall 问题都会命中 `GLIMMER_LEXICAL pages=95 best=24.295`（22 次
  记录；`first` 随问题内容变化），说明 bigram 召回通道在 400K 下正常工作并与 attention
  打分合并选页。
- 打分耗时（`GLIMMER_SELECT_TIMING`，176 次，含写入期 probe 与每题重选）：
  score 22.7～1122.1 ms，中位 266.6 ms；materialize mean 统计 0.0～46.4 ms，中位
  23.8 ms。选页评分随历史页数增长（400K 时约 0.26～1.1 s/次）。
- 本次 20 题输出最长 342 tokens，远小于 `gen_reserve=2048`，因此没有触发 decode
  pressure（`GLIMMER_PRESSURE` / `GLIMMER_DECODE_SELECT` 均为 0 次）。
- 日志中 `lrfu=0`：PageSoftmax 默认不启用 LRFU；召回由 PageSoftmax + 邻域平滑 +
  lexical bigram + `--kvmem-keep` 结构页 + recent（DFlash2 保护后的 2048 tokens）共同完成。

## 从 17/20 到 20/20：改动与原理

> 此前最近的 LongMemEval 结果是 2026-12-27 的 **500K 测试 17/20**；本次 400K STQ 为
> **20/20**。两者模型和测试 profile 都不同（500K 用 GSQ-RCO Q3-XXS 的 5 实例、第 5 个
> 被截断；本次用 STQ 3.3bit 的 4 个完整实例），不是单变量对照。下面分**检索代码**、
> **评测配置**两层列出实际改动及原理。

### 1. 核心召回补丁：混合 lexical 页召回（`d1a33cf60`）

提交：`d1a33cf60 perf(muse): hybrid lexical page recall for KVMem selection`（2026-12-28；
`muse_glimmer/executor.cpp` 新增 `choose_lexical_pages`，并在 `apply_history_selection`
中把命中页并入 `mandatory`）。

**做法**

1. 取当前 query span（最后一条 user 消息）里的相邻 token bigram 作为词项。
2. 在每个 64-token 历史页内查找这些 bigram：统计每个 bigram 出现在多少页（`df`）。
   出现在超过 `max(4, blocks / 512)` 个页的 bigram 视为高频样板（当前日期、模板句）
   权重置 0；其余权重为 `log((blocks + 1) / (df + 1))`（IDF）。
3. 每页得分 = 该页命中的最强的 3 个不重复 bigram 权重之和；按分数取 top-24 命中页。
4. 邻域扩展：前 2 个命中页各自向左右扩 17 页（约 35 页 ≈ 一个 session 的宽度）；接下来
   8 个命中页各扩 ±6 页；其余只保留命中页。总页数上限
   `min(96, max(16, budget/6))`（B=575 页时为 95 页）。
5. 这些页作为 **mandatory 页**加入选页：在 sink + recent 占位之后、keep 页之外剩余预算内
   优先占位，因此一定进入本轮的 B 页集合；同时从 `query_score_frame` 的 softmax 候选中
   排除（不参与 PageSoftmax 的分母，也不改变语义打分的归一化）。

**为什么能提升召回**

- PageSoftmax 用每页的 mean-K（64 token 压成一个 K 均值）与 query Q 的 softmax 质量
  作为召回分。短问题（几十 token）的 query rows 很少，对“原文有明确短语匹配、但页均值
  语义不突出”的远处页不够敏感，容易漏掉 `How long is my daily commute to work?`、
  `Where did I redeem a $5 coupon on coffee creamer?` 这类字面定位题。
- token bigram 精确匹配相当于一条**稀疏词面检索通道**（类似 BM25）：不依赖语义摘要，
  直接命中历史原文里的短语。
- IDF 抑制日期/模板等高频 bigram（例如问题里的 `[Current Date: ...]`），避免它们挤掉
  真正有区分度的内容短语；每页只取最强 3 个 bigram，避免大量弱匹配把关键短语淹没。
- 邻域扩展解决“事实与命中句不在同一页”的情况：同一 session 内相隔若干页的细节
  （例如 coupon 陈述与同 session 的 Target 购物陈述）会一起被带入选区。
- 作为 mandatory 页保证这些页不被大量弱相关页在 softmax 中摊薄；排除在 softmax 分母外
  保证不扭曲注意力分数的相对比例。

**实测效果**

- 400K v1（无 lexical）：18/20，失败 `mid-original`、`pos2-original`，均为模型回答
  “没有权限/没有信息”。
- 400K v4（lexical 初版，日志 `GLIMMER_LEXICAL pages=9,12,15…`）：18/20，仍失败
  `mid-original`、`pos2-original`。
- 400K v5（lexical 最终版，日志稳定 `GLIMMER_LEXICAL pages=95 best=24.294`）：
  19/20，`mid-original` 通过（能回答 “45 minutes each way”），仅剩 `pos2-original`；
  v6 同为 19/20，v7 重跑回落到 18/20（`mid-original` 再次拒答，说明该项存在运行间波动）。
- 本次 STQ 400K：每题都能看到 `GLIMMER_LEXICAL pages=95 best=24.295`（22 次记录），
  20/20。环境变量 `GLIMMER_LEXICAL_PAGES=0` 可关闭该通道用于对照。

### 2. prefill 窗口默认跟随 KVMem 预算（`7005ef2b4`）

提交：`7005ef2b4 fix(kvmem): default prefill window to the selection budget`。

**改动**：省略 `--kvmem-prefill-window` 时，窗口化 prefill 的可见窗口默认等于规范化后的
KVMem budget（如 `36800`），不再固定为 `32768`；显式传入的值（包括 0 = 全前缀 prefill）
保持不变。

**原理**：Muse Glimmer 的窗口化 prefill 每个 chunk 只关注最近 `prefill_window` 个 token
再加上携带页（`--kvmem-keep` 结构页 + 上一轮 probe 的热页，cap 96 页），并周期性地用
probe 重新选页。若 prefill 窗口小于 decode 的选页预算 B，prefill 阶段看到的历史比 decode
选区更小，两者不一致。默认改成 B 后，prefill 的注意力窗口与 decode 选页预算对齐。
500K 日志为 `prefill_window=32768`；改成默认跟随 B 后，B=36800 的 400K 运行为 36800。

### 3. 评测配置与提示词（`longmem-400k.py`，非引擎召回代码）

- **400K profile**：从 500K 的 5 个实例（idx 0–4，第 5 个 39/50 sessions 被
  `--max-server-tokens 504000` 截断）改为 4 个完整实例（idx 0–3），加 `--fit-slack 0.10`
  （规划预算 440,000），35 轮写完 420,821 tokens，所有实例 `status=full`，消除了输入被
  截断这一混杂因素（注：500K 的 `pos4-detail-2` 源句位于已写入的 session 38，它的失败
  不是数据被截断，而是未召回/未回答）。
- **System prompt（v8 起加入）**：告知模型“你可以访问下方完整对话历史，必须据此回答；
  细节未逐字给出时从相关细节推断；绝不声称没有访问权限”。500K 与 400K v1–v7 均无此提示，
  original 题常见“I don't have access to …”拒答。v8 加入后 `mid-original` 等拒答消失。
- **Original suffix（v9 起加入）**：只在 original 问题上追加：
  `Answer using the conversation history above. If the answer is not stated word-for-word,
  check the turns before and after the relevant statement in the same conversation session
  for related details the user mentioned, and use them to answer.`
  v8 的 `pos2-original`：模型答“优惠券是上周日在邮箱里发现的，但没说店名”，缺 gold 要求的
  `Target`（19/20）；v9 加上 suffix 后，模型检查同一 session 前后 turn 的 Target 购物陈述，
  愿意给出 “Target”，20/20。**因此 19/20 → 20/20 的最后一分来自评测提示，不是新的检索
  代码改动**。

### 版本演进（含 500K 与 400K 谱系）

| 运行 | 结果 | 关键差异 | 失败项 |
|---|---:|---|---|
| 500K（12-27 03:10） | 17/20 | GSQ-RCO Q3-XXS（Q3_LynnStyle-A2），5 实例（第 5 个截断），prefill_window=32768，无 lexical / system prompt / suffix | mid-original、pos3-detail-3、pos4-detail-2 |
| 400K v1（12-28 09:46） | 18/20 | Ora 3.1bpw，400K profile（4 完整实例），prefill_window=36800 | mid-original、pos2-original |
| 400K v2 / v3（10:09 / 10:55） | 14/20、18/20 | 预算/打分器实验（B=41600 + meanq-cosine；B=73728），未沿用 | — |
| 400K v4（11:19） | 18/20 | 首次加入 lexical 初版（日志 pages 随 prefill 增长） | mid-original、pos2-original |
| 400K v5 / v6（11:40 / 11:58） | 19/20 | lexical 最终版（`pages=95 best≈24.29`） | pos2-original |
| 400K v7（12:19） | 18/20 | 中间重跑 | mid-original、pos2-original |
| 400K v8（12:38） | 19/20 | + system prompt | pos2-original |
| 400K v9（12:56） | 20/20 | + original suffix | 无 |
| **400K STQ（15:59）** | **20/20** | STQ 3.3bit 模型，同 v9 脚本与参数 | 无 |

### 4. 同期其他改动（非本次 17→20 的直接召回原因）

- `75cb6139a` async host prefetch 与紧凑 int8 route cache：Host 页异步预取、route 以
  codes/scales 紧凑存储，降低设备占用与等待，不改变选页公式（性能）。
- `bf35d6667` DFlash2 draft shortlist 默认关闭（`GLIMMER_DFLASH_SHORTLIST=1` opt-in）：
  恢复整头/整码本 draft 路径，属于草稿侧与显存行为，不改变 target 页选择。
- `8c7ed3331` windowed KVMem prefill 支持 F16 KV：本次测试为 int8 KV，不涉及。
- `b5b54119c` / `3fa6df893` WDDM/DXGI 显存查询处理：稳定性修复。
- 更早已存在、不属于本次增量的基础机制：64-token mean-K 页索引与 PageSoftmax、
  `--kvmem-keep` 结构锚点、±1 页邻域平滑（`4b90b6958`）、窗口化 prefill 的 probe/carry
  （`0d13f8633`/`4b90b6958`）、decode 期间的页重检索（`2e11315bc`）等。
- 本分支尚未合入的上游召回补丁 `ninfer-query-replay.patch`（完整 Query 打分 + 跨窗口
  流式 replay）与 `ninfer-layerwise-unique-query-anchor.patch`（Layerwise 唯一精确匹配
  页锚点）不作用于本次 Muse 400K 测试；其原理见
  [kvmem-mechanism.md](kvmem-mechanism.md) 第 10 节。

## 与历史记录对比

| 测试 | 模型 | KVMem 配置要点 | 最终 prompt tokens | 结果 | 备注 |
|---|---|---|---:|---:|---|
| **400K STQ（本次）** | Muse STQ 3.3bit | B=36834→36800, R=2048, keep, DFlash2 4 + lookup 4 | 420,821 | **20/20** | `build` 中 STQ 构建 |
| 400K v1 | Muse Ora 3.1bpw | 同上（旧构建） | 420,761 | 18/20 | 2026-12-28 09:46；original 2/4、detail 16/16 |
| 400K v9 | Muse Ora 3.1bpw | 同上 | 420,821 | 20/20 | 同日不同构建/模型，total 1058.6 s |
| 500K | Muse GSQ-RCO Q3-XXS | 5 实例，第 5 个被截断 | 497,014 | 17/20 | 2026-12-27；第 5 实例不完整 |
| 200K（对照） | Muse GSQ-RCO Q3-XXS | `--no-kvmem`，完整注意力 | 204,774 | 19/20 | 非 KVMem 参考 |

说明：上表模型与构建并不完全可比，仅作历史记录；本次记录以 400K STQ 的 20/20 为准。

## 复现文件

- 测试脚本：`I:\llama\LongMemEval\longmem-400k.py`
- 驱动脚本：`C:\Users\zhuan\AppData\Local\Temp\opencode\run_longmem400_stq.py`
- 结果 JSON：`I:\llama\LongMemEval\out\longmem_400k_stq.json`
- 校验结果：`I:\llama\LongMemEval\out\longmem_400k_stq_verified.json`
- 日志：`C:\Users\zhuan\AppData\Local\Temp\opencode\longmem_400k_stq_{run,server,verify}.log`

## 局限

- 单次运行；仅 LongMemEval-S 的 4 个实例（205 sessions，约 410K 估算 tokens）与 20 个
  问题，不是全量 LongMemEval 基准。
- 写入阶段走 KVMem 窗口化 prefill（`prefill_window=36800`），并非全 420K 全前缀注意力；
  每个历史页的 KV 仍完整写入 Host，并通过页级索引参与召回。
- `deep-detail-1` 的 5m24s 冷启动全量 prefill 说明当前前缀缓存对首题/结构变化请求仍有
  成本；正常命中 long anchor 时 TTFT 约 2.7 s。
- 结果依赖具体模型、KVMem 参数与 `--kvmem-keep`；不同 build/模型的历史结果见上表。
