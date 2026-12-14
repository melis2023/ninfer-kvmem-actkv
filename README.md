# KVMem + ActKV · ninfer 后端

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者。

**完整修补记录见 [docs/CHANGELOG.md](docs/CHANGELOG.md)。**

## Qwen4-35B-A3B 支持（2026-12-07）

### 速度

RTX 5060 Ti 16 GB + 32 GB 系统内存。

#### 128K 固定测试（127K prompt / 128 output，2026-12-14 重测）

测试配置：RTX 5060 Ti 16 GB + 32 GB 系统内存，`--max-context 131072 --prefill-chunk 2048`，
host experts `--expert-cache-mib 8000`，`--host-kv-mib 2048 --kv-resident 8192`，q4 表，
vision overlay 16384。不是 `--kv-resident all`；日志中 device KV 为 seal2 277 MiB、seal4 297 MiB。

llm_speedtest 固定词表 prompt（127,070 token），输出 128，单并发，temperature 0.9 / top_p 0.1。
`prefill` / `decode` 为服务端日志值，`accept` 为草稿接受率。MTP 为 3 drafts（草稿 KV bf16），
DFlash2 为 4 drafts。

**UD-IQ4_XS + q4 表（质量优先）**

| KV | spec | prefill | decode | accept |
|---|---|---:|---:|---:|
| seal2 | MTP 3 | 1.81k | 47.6 | 50.7% |
| **seal3** | **MTP 3** | **1.84k** | **54.3** | 56.0% |
| seal4 | MTP 3 | 1.83k | 43.6 | 52.4% |
| rk8v4 | MTP 3 | 1.68k | 47.2 | **56.0%** |
| **seal2** | **DFlash2 4** | 1.68k | **60.2** | **53.8%** |
| seal3 | DFlash2 4 | 1.73k | 58.2 | 45.6% |
| seal4 | DFlash2 4 | 1.82k | 49.4 | 41.1% |
| rk8v4 | DFlash2 4 | 1.82k | 52.8 | 44.0% |

**GSQ-RCO IQ3_S + q4 表（速度优先）**

| KV | spec | prefill | decode | accept |
|---|---|---:|---:|---:|
| seal2 | MTP 3 | 2.37k | 54.0 | 58.7% |
| **seal3** | **MTP 3** | 2.35k | **65.0** | **66.7%** |
| seal4 | MTP 3 | 2.41k | 47.9 | 51.3% |
| rk8v4 | MTP 3 | 2.24k | 56.4 | 52.4% |
| seal2 | DFlash2 4 | 2.12k | 80.4 | 56.4% |
| **seal3** | **DFlash2 4** | 2.47k | **84.7** | 42.6% |
| seal4 | DFlash2 4 | **2.57k** | 66.4 | 37.3% |
| rk8v4 | DFlash2 4 | 2.52k | 79.6 | 43.5% |

#### KV 内存占用（128K）

| KV | 128K host KV | 每 token | 相对 BF16 | 相对 rk8v4 | 32K 全驻留 device |
|---|---:|---:|---:|---:|---:|
| BF16（理论） | ~3,072 MiB | 24 KiB | 1.00× | 3.01× | — |
| rk8v4 | 1,020 MiB | 8.0 KiB | 3.0× | 1.00× | 255 MiB |
| seal4 | 660 MiB | 5.2 KiB | 4.6× | 0.65× | 165 MiB |
| seal3 | 500 MiB | 3.9 KiB | 6.1× | 0.49× | 125 MiB |
| **seal2** | **340 MiB** | **2.7 KiB** | **9.0×** | **0.33×** | **85 MiB** |

host KV 为 128K 上下文、`--host-kv-mib` 模式实测；32K 全驻留是 `--kv-resident 32768` 的 device KV。
128K 全驻留 state（含 GDN 与 indexer，不是纯 KV）：rk8v4 1,252 MiB，seal2 572 MiB，seal4 892 MiB。
MTP 草稿 KV（128K，1 层）：bf16 约 256 MiB，fp8/int8 约 128 MiB。

结论：

- **UD-IQ4_XS**：DFlash2 用 **seal2**（60.2 tok/s），MTP 用 **seal3**（54.3）。
- **GSQ-RCO IQ3_S**：DFlash2 用 **seal3**（84.7），MTP 用 **seal3**（65.0）；rk8v4 虽接近（DFlash2 79.6），但 KV 约 3 倍大。
- GSQ 在这组上快约 20–45%，但 IQ3_S 的质量低于 IQ4_XS；按质量/速度取舍。
- prefill 最高是 GSQ seal4/seal3（2.47–2.57k），UD-IQ4_XS 最高是 seal4/rk8v4（1.82k）。
- 这组是固定测试口径，与更早的生产测速（host KV + resident 8192、temp 0）不可直接混比。

> **SealKV 来源**：seal2/seal3/seal4 的行内量化与窗口解码借鉴了
> [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) 的 `kv_sealkv` 实现；
> 本仓库的逐行布局、BF16 staging、QSA 接入和 paged KV 适配是在其基础上的移植，该kv量化精度属于实验性移植，具体可等后续测试。

#### 4K KV 质量对比（PPL / KL / Top-1）

同一段 7,199-token 文本，`--context 4096 --stride 2048`，`--kv-resident all`，host experts，
`--no-ngram-table`；以 BF16 KV 为参考，取前 4,096 个位置。KL/RMSE/Cosine 用 top-20 logprob
近似（覆盖率约 30%），绝对值只用于同一测试内的相对比较。

| KV | 128K host KV | PPL | 4K Mean KL | 4K Max KL | 4K Top-1 | 4K RMSE | 4K Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | ~3,072 MiB | 18.703 | — | — | — | — | — |
| int8 | ~1,320 MiB | 18.713 | **0.1510** | **3.394** | **94.46%** | **3.330** | **0.8706** |
| nvfp4 | ~720 MiB | 18.755 | 0.2076 | 4.663 | 93.11% | 3.897 | 0.8468 |
| rk8v4 | 1,020 MiB | **18.688** | 0.1871 | 3.449 | 93.97% | 3.781 | 0.8518 |
| seal4 | 660 MiB | 18.763 | 0.1694 | 5.092 | **94.46%** | 3.520 | 0.8627 |
| seal3 | 500 MiB | 18.887 | 0.2338 | 8.630 | 92.60% | 4.100 | 0.8379 |
| **seal2** | **340 MiB** | 18.774 | 0.3935 | 11.436 | 88.25% | 5.004 | 0.7983 |

128K host KV：seal/rk8v4/BF16 为实测，int8/nvfp4 按 `paged_kv_storage` 的每向量字节比例估算
（int8 为 BF16 的约 52%，nvfp4 约 28%）。本表为当前代码统一重测结果，替换了此前 block 实验的旧记录；
seal2/3/4 的 Max KL 因 tail-biting Viterbi 出现少数离群位置而高于旧值，均值/RMSE/Top-1 持平或更优。

指标注释：

- **PPL**：`exp(平均 token 负对数似然)`，越低越好；rk8v4 最低，seal2/3/4 比 BF16 高 0.2–0.9%。
- **4K Mean / Max KL**：与 BF16 next-token 分布的 KL，越低越好；top-20 近似，绝对值偏大，只看相对排序。
- **4K Top-1**：与 BF16 的“最可能 token”一致率，越高越好；94.46% 表示约 5.5% 的位置 argmax 不同，不是 5.5% 的句子错误。
- **4K RMSE / Cosine**：top-20 logprob 向量的误差/余弦相似度，RMSE 越低、Cosine 越接近 1 越好。
- 结论：int8 的 KL/RMSE/Cosine 全面最优；seal4 的 Mean KL 优于 rk8v4、Top-1 与 int8 并列最高，是最省的 seal 精度；
  nvfp4 居中；seal2 最省内存但 argmax 差异最大。BF16/int8/rk8v4 的 top-k dump 与基线逐字节一致，
  说明本表的 seal 精度改动未影响其他渠道。

#### WebUI · 鹈鹕骑车 HTML（xhigh）

同一组参数（UD-IQ4_XS + q4，`--kv-resident 8192`，DFlash2 4），通过 OpenAI chat 接口让模型生成
“鹈鹕骑车”的单文件 HTML（SVG + CSS 动画），`reasoning_effort: xhigh`，`max_tokens 65536`。

| KV | prompt | output | prefill | decode | accept | TTFT | total | HTML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seal2 | 181 | 54,770 | 101.4 | 70.1 | 54.2% | 1.8s | 13m 3.2s | 16.0 KB |
| seal3 | 181 | 39,492 | 78.1 | 67.1 | 51.3% | 2.3s | 9m 51.2s | 19.0 KB |
| seal4 | 181 | 54,021 | 59.5 | 63.6 | 54.8% | 3.0s | 14m 13.1s | 15.4 KB |
| rk8v4 | 181 | 22,108 | 54.9 | 82.9 | 50.3% | 3.3s | 4m 29.9s | 11.5 KB |

短 prompt 的 prefill 由固定开销主导；这组主要看 decode、总生成 token 和完成时间。四组都正常 `stop`，
但 xhigh 的思考长度差异很大（seal2 54.8K、seal4 54.0K、seal3 39.5K、rk8v4 22.1K token），
所以总耗时不能直接横向比较。按单 token decode：rk8v4 82.9 > seal2 70.1 > seal3 67.1 > seal4 63.6。
seal2/3/4 为优化后重跑的完整 HTML 成品（seal4 用全块编码保证品质），rk8v4 沿用成品、数字为重测值。生成文件：
[seal2](docs/performance/pelican-bike-seal2.html)、
[seal3](docs/performance/pelican-bike-seal3.html)、
[seal4](docs/performance/pelican-bike-seal4.html)、
[rk8v4](docs/performance/pelican-bike-rk8v4.html)。

### 启动命令

#### 35B · DFlash2 4（推荐）

**UD-IQ4_XS + q4（质量优先，seal4）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype seal4 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec dflash2 --draft-tokens 4 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

**GSQ-RCO IQ3_S + q4（速度优先，seal3）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype seal3 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec dflash2 --draft-tokens 4 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

#### 35B · MTP 3（草稿 KV bf16）

**UD-IQ4_XS + q4（质量优先，seal4）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype seal4 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec mtp --draft-tokens 3 --mtp-kv-dtype bf16 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

**GSQ-RCO IQ3_S + q4（速度优先，seal3）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype seal3 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec mtp --draft-tokens 3 --mtp-kv-dtype bf16 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

#### 35B 配置选择

| 场景 | 模型 | KV | spec | decode（128K 固定测试） |
|---|---|---|---:|---:|
| 质量优先 · DFlash2 | UD-IQ4_XS | seal2 | DFlash2 4 | 60.2 |
| 速度优先 · DFlash2 | GSQ IQ3_S | seal3 | DFlash2 4 | 84.7 |
| 质量优先 · MTP | UD-IQ4_XS | seal3 | MTP 3 bf16 | 54.3 |
| 速度优先 · MTP | GSQ IQ3_S | seal3 | MTP 3 bf16 | 65.0 |

- 公共参数：`--expert-cache-mib 8000 --host-kv-mib 2048 --kv-resident 8192 --prefill-chunk 2048`
- 短上下文可把 `--kv-resident` 调大；128K 下 resident 8192 的 prefill/decode 最平衡

#### 27B（历史配置）

GSQ-RCO IQ3_S + DFlash2 4，256K KVMem：

```bat
I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe ^
  "I:\model\ninfer\Qwen3.8-27B-GSQ-RCO-IQ3_S-q4km-mtp-dflash2.ninfer" ^
  --host 127.0.0.1 --port 18200 --model-id ninfer-27b ^
  --max-context 262144 --prefill-chunk 256 ^
  --kvmem-budget 36834 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 ^
  --kvmem-keep --device-state-slots 0 --ngram-draft-tokens 20 ^
  --kv-dtype rk8v4 --spec dflash2 --draft-tokens 4 ^
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --vision --vision-residency cpu --vision-max-merged 256 ^
  --default-reasoning-effort xhigh
```

27B 的 `--device-state-slots 0` 关闭额外的 device checkpoint 缓存，释放约 186.8 MiB；
并发仍由 `--max-concurrency` 控制，默认 1。

### 模型推荐

| 模型 | 下载 | 显存 | 场景 | 地址 |
|---|---:|---:|---|---|
| Qwen4-35B-A3B GSQ-RCO IQ3_S + q4 表 | 17.6 GB 工件 | 16 GB（专家在 host/disk） | 速度优先，128K；DFlash2 84.7 / MTP 65.0（128K 固定测试） | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Qwen4-35B-A3B UD-IQ4_XS + q4 表 | 32.04 GB（2 分片） | 16 GB（专家在 host/disk） | 质量优先，128K；DFlash2 60.2 / MTP 54.3（128K 固定测试） | [unsloth](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 | 12.94 GiB 工件 | 16 GB | 27B 通用，256K KVMem | — |

### n-gram 表推荐

| 表 | 大小 | 用途 | 地址 |
|---|---:|---|---|
| q4-ngram（IQ4_NL） | 10.7 GiB（源 11.52 GB） | **默认**；128K MTP 3 接受率：UD-IQ4_XS seal3 56.0% / rk8v4 56.0%，GSQ seal3 66.7% / seal2 58.7% | [unsloth engram](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/file/view/master/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file) |
| q8-ngram（Q8_0） | 20.3 GiB（源 21.76 GB） | 高精度对照；128K 固定测试未重测 | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/file/view/master/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |

GSQ 工件只带 n-gram 配置，不带表数据，需要显式传入：

```bat
--ngram-table "I:\model\q4km\q4-ngram.ninfer"
```

启动日志应出现 `n-gram table read from its table artifact`。

注意：Qwen4 MoE 的 DFlash2 只用自己的 drafter，**不支持 ngram copy proposals**
（`--ngram-draft-tokens` 对其无效）。n-gram 表只用于 PLE / proposal head 查表。

### KVMem 修复

工具调用多轮复用时，旧 `window.statistics` 的 query span 与新请求不同，会触发：

```text
KVMem query range changed inside one prefill
```

修复（`memory_statistics.cpp`）：保留 key sums，重置 query 相关累积
（`query_begin/end`、`query_tokens`、`query_rows`、`query_sum`），不再让 worker 崩溃。

## 核心机制

### keep：工具调用锚点

`--kvmem-keep` 把长会话里最容易丢失的工具上下文固定保留：

- 工具消息分类：Call / Result / Error / Mutation / Read
- Error 最近 2 条固定保留，cap 3% B
- write/edit 成功结果最近 2 条，cap 3% B
- 普通工具消息最近 4 条，cap 8% B
- 同一文件 read 只保留最近一次，重复读取不再挤占上下文
- WorkBuddy 大写 `Read`/`Edit`/`Write` 与混合路径分隔符统一后再分类
- `KVMEM_PROMPT_PIN` 输出 `tool_msgs` / `tool_success`

keep 还包含动态 sink/recent：

- sink 取 `[0, first_user)` 的实际页（cap 10% B）
- recent 取最后 8 条消息的实际页（cap 15% B）
- recent 仅在请求带 tools 时启用，纯文本长对话回退固定 recent

实测 dsh 32 个工具：system 1,447 / tools 7,364 / task+brief 约 360 token，
keep 实际占用约 25% B，剩余 75% 留给检索。

### dsh 思考等级即时切换

dsh 聊天窗口可临时切换思考等级（off / low / medium / xhigh）：

- `tool` 消息可携带 `reasoning_effort`，请求顶层未指定时生效（最后一条 tool 优先）
- pi-ai UA（`pi (...)`）省略 effort 时解析为 off
- 顶层显式 effort 始终优先

注意：Qwen3.8 把思考指令渲染在 **system 开头**，切换等级会改变 prompt 前缀，
**需要全量 prefill**（192K 约 5–7 分钟）。

### KVMem pressure

长会话 + 历史 restore + 工具锚点时，pressure 重选可能遇到不在 `state.pages` 的
mandatory 页。现在有完整 host archive 时保留在 working set 让 `WindowMemoryBackend`
restore；没有持久副本时降级丢弃并打日志，不再让 worker 退出。
日志字段：`KVMEM_PRESSURE cold_mandatory=N recovered=N dropped=N`。

## 性能

### 27B 128K / 256K

128K 代码（148,774 token，补函数）：

| 后端 | prefill | decode | 接受率 | wall |
|---|---:|---:|---:|---:|
| DFlash2 + q3km，draft 4 | 884.6 | 71.5 tok/s | 82.1% | 340.8 s |
| **MTP + q3km，draft 3** | 887.0 | **76.3 tok/s** | **86.9%** | 340.8 s |

128K 总结（126,668 token）：

| 后端 | prefill | decode | 接受率 | wall |
|---|---:|---:|---:|---:|
| DFlash2 + q3km，draft 4 | 904.8 | 45.8 | 28.3% | 288.5 s |
| **MTP + q3km，draft 3** | 904.8 | **47.7** | **40.8%** | 280.9 s |

256K（253,099 token）：

| 启动器 | 草稿 | KV | prefill | decode | 接受率 | wall |
|---|---|---|---:|---:|---:|---:|
| dflash | draft 4 | nvfp4 | 854.8 | 50.5 | 37.8% | 597.4 s |
| mtp | draft 3 adaptive | int8 | 803.3 | 47.5 | 40.7% | 630.9 s |

### 鹈鹕 / 短 prompt

鹈鹕 HTML draft 扫描（72 token prompt，ngram 0）：

| draft | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| decode | 68.8 | **71.4** | 70.6 | 67.8 | 64.0 |
| 接受率 | **65.7%** | 54.9% | 48.4% | 42.4% | 38.1% |

| 场景 | decode | 接受率 |
|---|---:|---:|
| WebUI 鹈鹕（2 工具，thinking 209） | **96.0 tok/s** | 76.7% |
| harness（38 工具，thinking 4,826） | 68.2 tok/s | 51.9% |
| agent 9.8K（ngram 0） | 87.8 tok/s | 70.8% |
| agent 9.8K（ngram 31 仲裁） | 89.2 tok/s | 68.1% |

### KV 精度

| | `nvfp4` | `rk8v4` |
|---|---:|---:|
| 52,864 窗口 runtime | **1.62 GiB** | 1.99 GiB |
| 启动 free | **835.8 MiB** | 645.9 MiB |
| 鹈鹕 decode（draft 4） | **73.2 tok/s** | 68.6 tok/s |
| 接受率 | **58.6%** | 51.3% |

`nvfp4` 是 16 GB 卡默认；`rk8v4` 的 key 保持 INT8，理论长上下文检索更稳，
代价是多约 0.37 GiB、decode 慢约 6%。

### 召回

| 测试 | 结果 |
|---|---|
| 256K NIAH，33 针 | **33/33**（同轮 / 终轮严格 / 并集） |
| 256K 跨工具 `send_alert` | **14/14** |
| 256K 三针（5% / 50% / 95%） | **3/3** |
| 128K NIAH（5% / 50% / 95%） | **3/3** |
| LongMemEval 54 题 | **54/60**（ActKV） |
| Agent 220K | **30/30** 逐轮工具召回 |

## 快速开始

1. 下载 `.ninfer` 工件，或按下方自行转换。
2. 35B：直接运行上面的 35B 启动命令，服务 `http://127.0.0.1:8080`，API key `sk123`。
3. 27B：直接运行上面的 27B 启动命令，服务 `http://127.0.0.1:18200`。
4. 两个服务都提供 OpenAI 兼容 API。

## 模型转换

转换工具从 Releases 下载（Python 3.11 + PyTorch/NumPy）。在 `backends/ninfer` 下运行：

```bash
python3 -m tools.convert \
  --model /path/to/conversion-input/metadata \
  --recipe qwen3_8_27b_gguf \
  --source gguf=Qwen3.8-27B-GSQ-RCO-IQ3_XXS-Uncensored-MTP.gguf \
  --source dflash2=Qwen3.8-27B-DFlash2-Q3_K_M.gguf \
  --source vision=mmproj-Qwen3.8-27B-Q8_0.gguf \
  --components text,vision,mtp,dflash2 \
  --name qwen3.8-27b-q3km \
  --out model.ninfer
```

- `dflash2` 源支持 GGUF、ModelOpt NVFP4、BF16、per-row FP8
- 直通草稿用 `dflash2_gguf_blocks.py`（默认配方）
- NVFP4 草稿走 `--override tools/convert/recipes/dflash2_import_nvfp4.py`

## 文档

| 文档 | 内容 |
|---|---|
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | 完整修补、测速、召回记录 |
| [docs/dflash2-passthrough-20261026.md](docs/dflash2-passthrough-20261026.md) | q3km 直通、draft 扫描、bypass/floor |
| [docs/dflash2-kvmem-fixes-20261018.md](docs/dflash2-kvmem-fixes-20261018.md) | DFlash2 × KVMem 首次修复 |
| [docs/kvmem-reselect-high-water-20261019.md](docs/kvmem-reselect-high-water-20261019.md) | 驱逐水位与 issue #6 |
| [docs/kvmem-actkv-lrfu-20261020.md](docs/kvmem-actkv-lrfu-20261020.md) | ActKV LRFU 与 LongMemEval |
| [docs/cuda-graph-calibration.md](docs/cuda-graph-calibration.md) | Graph 探针与启动数据 |
| [docs/multi-backend.md](docs/multi-backend.md) | 后端能力与启动说明 |
