# KVMem + ActKV · ninfer 后端

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者，kvmem已经更新0.19，包含部分新pr提交，https://github.com/kvmem/kvmem/releases/tag/v0.19.0-rc1

**所有修补、测速与召回数据汇总在 [docs/CHANGELOG.md](docs/CHANGELOG.md)。**

## Qwen4-35B-A3B 支持（2026-12-07）

### Qwen4 MoE 更新

- `3979c57c`：MoE decode 与 workspace 优化
- `c13957a2`：PDL dependent launch + side-stream chains
- 128K 上下文 / 800 tokens，RTX 5060 Ti 16 GB：

| 模型 / 配置 | decode |
|---|---:|
| GSQ IQ3_S + DFlash2 d4 min-p 0.7，cache 7600，prefill 2048 | **85.0 tok/s** |
| GSQ IQ3_S，spec none | 54.1 tok/s |
| Q4_K_M + DFlash2，cache 7600 | 50.7 tok/s |
| Q4_K_M，spec none | 38.2–42.1 tok/s |

GSQ IQ3_S 的专家在 pinned host 内存（11216 MiB）和磁盘（1296 MiB），GPU 只放 3.48 GiB 权重，16 GB 卡可以跑 128K。

### GSQ IQ3_S 与 n-gram 表

GSQ 工件只带 n-gram 配置，不带表数据，直接复用 Q4_K_M 的 Q8_0 表：

```bat
--ngram-table I:\model\apex\qwen4moe-ud-q4km-ngram.ninfer
```

GSQ 的 PLE rows 与 Q4_K_M 表匹配，启动日志会显示：

```text
n-gram table read from its table artifact
```

注意：Qwen4 MoE 的 DFlash2 只用自己的 drafter，**不支持 ngram copy proposals**（`--ngram-draft-tokens` 对其无效）。n-gram 表只用于 PLE / proposal head 查表。

### 启动脚本

```bat
REM Qwen4-35B-A3B GSQ IQ3_S + DFlash2，128K，port 8080，API key sk123
workers\ninfer\start-moe-qwen4moe-gsq-iq3s-dflash2.bat

REM Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2，256K KVMem，port 18200
workers\ninfer\start-kvmem-ninfer-27b-gsq-dflash2.bat
```

27B 脚本在 16 GB 卡上使用：

```bat
--device-state-slots 0
```

这会关闭额外的 device checkpoint 缓存，释放约 186.8 MiB；并发仍由 `--max-concurrency` 控制，默认 1。

### 模型推荐

| 模型 | 大小 | 显存 | 场景 |
|---|---:|---:|---|
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 | 12.94 GiB | 16 GB | 27B 通用，256K KVMem |
| Qwen4-35B-A3B GSQ IQ3_S + DFlash2 | 17.21 GiB | 16 GB（专家在 host/disk） | MoE 35B，128K，约 85 tok/s |
| Qwen4-35B-A3B UD-Q4_K_M + DFlash2 | 17.21 GiB | 16 GB（专家在 host/disk） | 质量优先，约 51 tok/s |
| Qwen4-35B-A3B APEX DFlash2 | 内嵌 n-gram | 16 GB+ | 免 `--ngram-table` |

### n-gram 表推荐

| 表 | 大小 | 用途 |
|---|---:|---|
| Qwen4-35B-A3B UD-Q4_K_M n-gram（Q8_0） | 20.27 GiB | GSQ IQ3_S / Q4_K_M 共用，PLE rows 匹配 |
| APEX 内嵌表（IQ4_NL） | 11.52 GB | APEX 工件自带，不需要额外参数 |

### 验证（2026-12-07，RTX 5060 Ti 16 GB）

| 测试 | 结果 |
|---|---|
| 27B 192K needle（4 针） | 4/4 cold + 4/4 warm |
| 27B 192K 项目测试（33 needle + 10 工具） | **33/33**，final strict 33/33，union 33/33 |
| 27B 工具调用 | 240 次，跨工具 `send_alert` 14/14 |
| 27B 鹈鹕骑车 HTML | 完整通过（8701 chars，4213 tokens） |
| 35B GSQ 鹈鹕骑车 HTML | 完整通过（9604 chars，4628 tokens） |
| 35B GSQ 启动 | 3.48 GiB GPU 权重 + 11216 MiB host experts + 1296 MiB disk |

### KVMem 修复

工具调用多轮复用时，旧 `window.statistics` 的 query span 与新请求不同，会触发：

```text
KVMem query range changed inside one prefill
```

修复（`memory_statistics.cpp`）：保留 key sums，重置 query 相关累积（`query_begin/end`、`query_tokens`、`query_rows`、`query_sum`），不再让 worker 崩溃。

## 更新日志（2026-11-06）

### 1. KVMem pressure 不再因 cold mandatory 页崩溃

问题：长会话 + 历史 restore + 工具锚点时，pressure 重选会检查 mandatory 页（sink / system / tool schema / brief / DFlash2 recent ring）是否仍驻留。某个页被 swap 或 restore 后不在 `state.pages`，旧代码直接抛：

```text
KVMem pressure cannot recall a cold mandatory page
```

worker 退出，请求返回 HTTP 500。

修复（`kvmem_window.cpp`）：

- cold mandatory 页有完整 host archive 时，保留在 working set，让 `WindowMemoryBackend` restore
- 没有持久副本时，从 mandatory 中降级丢弃并打日志，不再打崩 worker
- 新增日志：`KVMEM_PRESSURE cold_mandatory=N recovered=N dropped=N`

测试（200K 多轮工具调用，dsh OpenAI 协议）：

| 请求 | prompt | prefill | decode | 结果 |
|---|---:|---:|---:|---|
| 第一轮 | 201,203 | 804.5 | 35.8 | HTTP 200 |
| 第二轮 | 251,409 | 751.6 | 74.8 | HTTP 200，restore frontier 201,196 |

```text
cold_mandatory: none
ERROR / FATAL / HTTP 500: none
```

测试脚本：`longctx_pressure.py`（dsh test 目录），按 dsh 的 assistant tool_calls + tool results 历史构造 200K+ prompt。

### 2. NVFP4 草稿头实测

本地找到三份 27B DFlash2 NVFP4 草稿：

| 工件 | 格式 | 能否转换 |
|---|---|---|
| `dflash2-nvfp4-modelopt` | ModelOpt NVFP4 | 可以，原样导入 |
| `yuanlin...NVFP4-drafter` | compressed-tensors NVFP4 | 可以，补 input divisor 兼容 |
| `Qwen3.8-27B-DFlash2-NVFP4.gguf` | GGML type 40 | 不可以，布局与 ninfer 的 `block_scale_k16_m128x4_v1` 不同 |

转换后草稿格式：

```text
QKV                    q8_g32_fp16
gate/up                nvfp4
attention/output       nvfp4
mlp/down               nvfp4
feature_projection     nvfp4
selector hidden        nvfp4
conv / norm / codebook bf16
```

64K 同条件对比（int8 KV，draft 4）：

| 草稿 | prefill | decode | 接受率 | free |
|---|---:|---:|---:|---:|
| q3km | 319.0 | 51.0 | 32.3% | 421 MiB |
| NVFP4 ModelOpt | 325.9 | 49.1 | 32.8% | 464 MiB |
| NVFP4 yuanlin | 325.3 | 49.3 | 33.0% | 449 MiB |

结论：

```text
NVFP4 草稿可用，但没有加速
decode 慢 3.3%–3.7%
接受率 +0.5–0.7pp，统计上不显著
模型大 130 MiB，显存基本不变
```

原因与代码一致：draft 4 走 `tokens <= 4 -> C4 SIMT`，weight-only A16，权重 4.5 bpw，不走 NVGEMM。

### 3. NVFP4 转换器兼容修复

- `tools/convert/nvfp4.py`：`nvfp4_maxabs` 只检查当前矩阵的 activation policy，不再被其他组件的 A8/A4 误拒
- `tools/convert/sources/compressed_tensors.py`：weight-only NVFP4 缺 `input_global_scale` 时返回 `None`
- `tools/convert/methods.py`：`import_encoded` 跳过缺失的 input divisor

### 4. WorkBuddy 工具成功锚点

WorkBuddy 使用大写 `Read`/`Edit`/`Write`，并且同一文件会混用 `C:/...` 与 `C:\...`。旧分类只匹配小写，导致成功读取/修改没有进入 keep 锚点，长会话里模型会反复 Read 同一文件。

修复：

- 工具名统一转小写后再分类
- 路径分隔符统一为 `/`
- 新增 `memory_tool_successes`，按 `(tool, file)` 去重，只保留最新成功记录
- keep 新增 4% B 的成功工具锚点，默认保留最近 2 条
- `KVMEM_PROMPT_PIN` 增加 `tool_success=N`

测试（WorkBuddy 风格 Read/Edit 历史）：

```text
tool_msgs=4
tool_success=2
HTTP 200
```

服务端只保证成功记录不被压缩，不能阻止客户端重复发起 Read；彻底去重仍需 WorkBuddy/agent 层缓存。

## 更新日志（2026-11-04）

### 1. 工具调用错误/修改锚点

问题：dsh 在大文件 edit 失败后会反复读取同一文件，`old_string not found` / `file changed since it was read` 被上下文压缩掉，模型丢失失败原因，形成 read -> edit 失败 -> read 的循环。

修复：

- 工具消息分类：Call / Result / Error / Mutation / Read
- Error 最近 2 条固定保留，cap 3% B
- write/edit 成功结果最近 2 条固定保留，cap 3% B
- 普通工具消息最近 4 条，cap 8% B
- 同一文件 read 只保留最近一次，重复读取不再挤占上下文
- `KVMEM_PROMPT_PIN` 增加 `tool_msgs`

测试（dsh headless，飞机大战.html）：

| 场景 | 工具序列 | 结果 |
|---|---|---|
| `lives: 3` -> `lives: 5` | read -> edit -> grep | 一次成功 |
| `lives: 99` -> `lives: 5` | read -> grep -> edit 失败 -> edit 真实值成功 -> grep | 6 步完成，无重复 read |

之前一次 30 分钟卡住是 dsh 沙箱权限（工作目录 `C:\WINDOWS\system32`，写 `I:\dsh` 被拒绝），不是 KVMem 问题。

提交：`c693456`。

## 更新日志（2026-11-02）

### 1. DFlash2 草稿 KV 精度同步
修复之前版本接受率低的问题，原因在于dflash2未做参数内kv精度同步，会导致智力降低，精度变差，接受率降低，暂只做了Int8。

DFlash2 的 draft ring 之前硬编码 BF16，与 target 的 `--kv-dtype` 无关。
新增 `--draft-kv-dtype`：

```text
bf16   默认，保持旧行为
int8   draft ring 用 int8 G64，与 target 的 int8 KV 对齐
```

实现：

```text
CyclicKVCache 支持 KvCacheStorage + scale planes + BF16 shadow
D128 int8 append kernel：量化写入 int8，同时写量化后的 BF16 shadow
sliding_window_attention 直接读 shadow，不再每步解量化
StateImage 同步 scales/shadow，restore 后重建 shadow
```

原理：

```text
draft 的 q 与 target 的 p 精度一致时，接受率上升
BF16 draft  54.2%
int8 draft  70.0%
64K decode  72.8 -> 87.4 tok/s
greedy 输出与 BF16 完全一致

128K（prompt 163,048，int8 KV，budget 32k，ngram off）

| draft | decode | 接受率 | prefill |
|---|---|---|---|
| 4 | 72.7 tok/s | 54.2% (13/24) | 333.3 |
| 5 | 67.7 tok/s | 44.8% (13/29) | 329.4 |
| 7 | 47.3 tok/s | 26.7% (12/45) | 333.1 |
```

### 2. Query replay 崩溃修复

```text
KVMem query replay has no complete exclusive checkpoint
```

原因：tool 续接恢复 fork 后的 StateImage 时，QueryReplay checkpoint 已不可用。

修复：`rewind_memory_query` 在 checkpoint 缺失、StateImage 非独占或 fork 未 settle 时返回 false，回退普通 prefill，不再 500。

### 3. ngram copy 收益仲裁恢复

0.19 rebase 时丢失了旧 fork 的 `NgramCopySignal`，ngram 又回到“有匹配就 copy”的行为。

问题：

```text
短匹配或不准确的 copy 也整轮走 ngram 宽验证
DFlash2 被跳过，验证宽度从 4 变成 15/31
copy 一直不中还继续 copy，比神经草稿慢
```

修复：

```text
expected_copy = (accepted / drafted) × match_length
copy 条件     = expected_copy > neural_expected × 1.3
前 2 轮无条件放行，用于建立样本
连续 8 轮拒绝后强制探测一轮
```

实测（8K 复制，DFlash2 draft 4，int8）：

| ngram | decode | ngram 接受 | 结果 |
|---|---:|---:|---|
| 0 | 100.6 tok/s | - | 基线 |
| 15 | 264.5 tok/s | 289/289，20 轮 | 2.6× |

128K 自由生成（prompt 163,065，输出 320 token）：

| ngram | decode | copy 轮 |
|---|---:|---:|
| 0 | 42.8 tok/s | - |
| 15 | 42.0 tok/s | 0 |

128K 下 ngram 没有收益时不触发 copy，decode 与 ngram 0 基本一致；之前 20 token “OK” 测试的 20% 差异来自小样本轮数噪声，不是 ngram 兼容问题。

### 4. DFlash2 草稿环 floor 修复

0.19 rebase 时丢失了 floor 公式里的 `masked_draft_ring_capacity()`。KVMem 重选后只保留一个 recent page（64 token），而 DFlash2 草稿环的 conditioning 容量是 2048 token，接受率被压到 30% 左右。

修复：

```cpp
floor = max(recent_blocks * 64, draft ring capacity)
```

覆盖三处：KVMem 重选、query restore、checkpoint restore。

64K（prompt 80,566，输出 2000 token，greedy，ngram 0）：

| | 接受率 | decode |
|---|---:|---:|
| 修复前 | 32.7% | 47.9 tok/s |
| 修复后 | 39.2% | 56.6 tok/s |

### 5. ngram graph 捕获 shadow 污染修复

ngram 开启时，CUDA Graph 捕获会写入 DFlash2 draft ring 的 int8 shadow；捕获后的 `zero_all` 只清零 code，没有清 shadow。slot 被复用时，DFlash2 读到捕获时的 proposal token shadow，接受率从约 65% 掉到 23%。

修复：`zero_slot` / `zero_all` 同步清零 `k_bf16` / `v_bf16` shadow，scales 保留。

8K 鹈鹕骑车，int8 draft，draft 4，ngram 15，8000 token：

| | decode | 接受率 | ngram |
|---|---:|---:|---:|
| 修复前 | 45.9 tok/s | 23.3% | 8 轮 |
| 修复后 | 93.9 tok/s | 66.7% | 101 轮 |
| no-graph 对照 | 84.9 tok/s | 64.2% | 90 轮 |

### 6. DFlash2 恢复路径与 ngram 竞争修复

- `clamp_masked_draft_floor`：重选/恢复后 floor 高于 conditioning frontier 时自愈，避免整环被 mask。
- recent 保留页：budget 满时至少保留 draft ring 容量（2048 token / 32 页），避免 draft conditioning 页被换出。64K 复测仍是 39.2%，说明当前瓶颈是 target 远程检索页与 draft 只看最近 2048 token 的不一致，不是 recent 页不足。
- ngram copy cursor：`NgramCopySignal` 拒绝 match 后清 `ngram_copy_source`，下一轮不再续旧 source。
- StateImage 恢复：`copy_from_host` / `copy_from_host_segments` 后从 int8 code/scales 重建 BF16 shadow，覆盖 full / Rest-only / contiguous 三条路径。

### 7. 最近工具调用锚点

`--kvmem-keep` 现在会把最近 4 条 tool call / tool result 消息与工具定义一起固定保留：

- assistant tool-call 消息（工具名 + 参数）
- 对应的 tool result 消息
- 默认 `tool_recent_messages = 4`，工具示例页 cap 为 `keep * 8%`
- `KVMEM_PROMPT_PIN` 增加 `tool_msgs` 字段

budget 满时，模型仍能看到上一次成功调用 `write` / `read` 的工具名和格式，降低 `bash` / `read_file` 等错误工具名和 `<tool_call>` 文本格式的概率。

注意：这只保留工具调用示例，不解析 `<tool_call>` XML，也不做工具名别名；这些仍需 parser 容错/别名补丁。

## 更新日志（2026-10-31）

### 1. DFlash2 同步

记录 `pending_features` 的捕获基准（`dflash_pending_base`），append 前校验起点一致；
所有非 decode 的 frontier 改写点（复用、恢复、forced tokens、快照）同步重置标记。
192K 262 轮 decode 零违约。

### 2. 思考等级临时切换（dsh）

dsh 聊天窗口可临时切换思考等级（off / low / medium / xhigh）：

- `tool` 消息可携带 `reasoning_effort`，请求顶层未指定时生效（最后一条 tool 优先）；
- pi-ai UA（`pi (...)`）省略 effort 时解析为 off，解决选 off 仍思考；
- 顶层显式 effort 始终优先。

注意：Qwen3.8 把思考指令渲染在 **system 开头**，切换等级会改变 prompt 前缀，
**需要全量 prefill**（192K 约 5–7 分钟）。

### 3. keep 动态开关

`--kvmem-keep` 开启后，sink 和 recent 自动对齐实际上下文：

- sink 取 `[0, first_user)` 的实际页（cap 10% B）；
- recent 取最后 8 条消息的实际页（cap 15% B）；
- recent 仅在请求带 tools 时启用，纯文本长对话回退固定 recent。

实测 dsh 32 个工具：system 1,447 / tools 7,364 / task+brief 约 360 token，
keep 实际占用约 25% B，剩余 75% 留给检索。

### 4. 内核与上游 ninfer 同步

- coupled drafts accept：单次采样同时完成接受判定和修正 token；
- invariant attention 作为可选项保留（`--invariant-attention`，默认关）；
- 移植 0.19 checkpoint / speculative store；
- 修复 FFMPEG 路径转义与 tool schema 顺序。

### 5. GPU 时钟下限

新增 `--gpu-clock-floor-mhz`：NVML 锁 `[floor, max]`，不抬高硬件上限。
**日常默认 0（不锁频）**；压测或长上下文可设 1500，实测负载 2790 MHz < 3090，非特殊情况可无需启用参数。

### 6. KVMem 最新召回机制

全量 page-softmax + graph 0.2（默认），动态 sink/recent，192K LongMemEval **20/20**。

| 配置 | 召回 | write | prefill | recall decode |
|---|---|---:|---:|---:|
| **rk8v4 B=41600，keep 动态（gated）** | **20/20** | **356 s** | **579** | **95.3** |
| rk8v4 B=41600，无 keep | 20/20 | 365 s | 530–750 | 91.3 |

结论：动态 recent 只服务于带工具的多任务对话；纯文本长对话保持固定 recent，
避免最近 8 条大消息挤占长召回所需的检索页。

## 当前推荐（2026-10-26）

| 项 | 推荐 |
|---|---|
| 工件 | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp-q3km.ninfer` |
| 草稿 | **q3km 直通**（Q4_K×10 + Q3_K×2，conv/norm BF16） |
| 草稿后端 | **DFlash2**，`draft 4`，`ngram 0`（agent 可用 15） |
| KV | `nvfp4`，B/R = 36,480 / 16,384（W=52,864） |
| CUDA Graph | **开**；探针校准 256 MiB，不需要 `--no-cuda-graph` |
| 驱逐 | 满窗口 100% |

```bat
  --port 18200 --model-id ninfer-27b --host 0.0.0.0 ^
  --max-context 262144  ^
  --prefill-chunk 256 ^
  --kvmem-budget 41600 --kvmem-gen-reserve 4096 --kvmem-host-mib 12288 ^
  --kvmem-lrfu --kvmem-keep ^
  --kv-dtype rk8v4 --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --spec dflash2 --draft-tokens 5 --ngram-draft-tokens 31 ^
  --vision --vision-residency cpu --vision-max-merged 256 ^
  --default-reasoning-effort xhigh  
```

16 GB 卡启动 free 约 780–955 MiB；B/R 按显卡调整，不要再加 `--no-cuda-graph`。

## 性能

### 128K 代码（148,774 token，补函数）

| 后端 | prefill（第一遍） | decode | 接受率 | wall |
|---|---:|---:|---:|---:|
| DFlash2 + q3km，draft 4 | 884.6 | 71.5 tok/s | 82.1% | 340.8 s |
| **MTP + q3km，draft 3** | 887.0 | **76.3 tok/s** | **86.9%** | 340.8 s |

自然停止，输出 120 token。decode 只有约 1.7 s，样本短；用 `ignore_eos` 强制 512 token
复测：DFlash2 62.5 / 47.1%，MTP 64.7 / 70.0%，方向一致。**代码任务上两者接近，MTP 略快
3–7%**；旧表里的 DFlash2 87.1 来自更早的二进制，当前版本不再复现。

### 128K 总结（126,668 token）

| 后端 | prefill | decode | 接受率 | wall |
|---|---:|---:|---:|---:|
| DFlash2 + q3km，draft 4 | 904.8 | 45.8 | 28.3% | 288.5 s |
| **MTP + q3km，draft 3** | 904.8 | **47.7** | **40.8%** | 280.9 s |

### 256K（253,099 token，两个启动器）

| 启动器 | 草稿 | KV | prefill（第一遍） | decode | 接受率 | wall |
|---|---|---|---:|---:|---:|---:|
| dflash | **draft 4** | nvfp4 | **854.8** | **50.5** | **37.8%** | 597.4 s |
| mtp | draft 3 adaptive | int8 | 803.3 | 47.5 | 40.7% | 630.9 s |

DFlash2 行为 2026-10-26 复测（q3km、`ngram 0`、当前二进制）；MTP 行仍是旧启动器数据。
253K prompt、输出 256 token；prefill 报告值 427.9 tok/s 含隐藏 replay，第一遍按两倍折算。

### 鹈鹕 HTML draft 扫描（72 token prompt，ngram 0）

| draft | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| decode | 68.8 | **71.4** | 70.6 | 67.8 | 64.0 |
| 接受率 | **65.7%** | 54.9% | 48.4% | 42.4% | 38.1% |

### 短 prompt / agent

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

`nvfp4` 是 16 GB 卡默认；`rk8v4` 的 key 保持 INT8，理论长上下文检索更稳，代价是多约
0.37 GiB、decode 慢约 6%。

### 召回

| 测试 | 结果 |
|---|---|
| 256K NIAH，33 针 | **33/33**（同轮 / 终轮严格 / 并集） |
| 256K 跨工具 `send_alert` | **14/14** |
| 256K 三针（5% / 50% / 95%） | **3/3** |
| 128K NIAH（5% / 50% / 95%） | **3/3** |
| LongMemEval 54 题 | **54/60**（ActKV） |
| Agent 220K | **30/30** 逐轮工具召回 |

## 关键修补

完整原因、提交和验证数据见 [docs/CHANGELOG.md](docs/CHANGELOG.md)。

| 类别 | 结论 |
|---|---|
| KVMem 驱逐 | 满窗口 100%；61K 从 55 次重选降到 **0 次**，wall 82.2 → 75.8 s |
| KVMem 召回 | ActKV LRFU；LongMemEval 54/60 vs EMA 50/60 |
| KVMem 传输 | 差异 restore；64K 163 ms → **33–51 ms** |
| DFlash2 × KVMem | envelope/floor/slot 修复；越窗接受率 1.5% → **42%** |
| DFlash2 bypass | 按期望收益判定；误关草稿 **0 次** |
| ngram 仲裁 | copy 只在收益 > 1.3× 草稿时触发；鹈鹕 74.7 vs 72.1 tok/s |
| CUDA Graph | 探针校准；省 **700–800 MiB**，开图 +6% |
| NVFP4 | Blackwell 保留 scale `0x7F` → 0（仅编译验证） |
| 模板缓存 | Jinja trim 后 cache boundary 不再丢失 |
| 平台 | sm70/sm75 源码支持（未真机验证） |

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

- `dflash2` 源支持 GGUF、ModelOpt NVFP4、BF16、per-row FP8；
- 直通草稿用 `dflash2_gguf_blocks.py`（默认配方）；
- NVFP4 草稿走 `--override tools/convert/recipes/dflash2_import_nvfp4.py`，
  详见 [docs/dflash2-nvfp4-20261023.md](docs/dflash2-nvfp4-20261023.md)；
- `kernel_projection` 与 conv 必须保持 BF16（prepare 路径没有量化内核）。

## 快速开始

1. 下载 `.ninfer` 工件，或按上文自行转换。
2. 双击 `workers/ninfer/start-kvmem-ninfer-dflash.bat`（DFlash2）或
   `start-kvmem-ninfer.bat`（MTP）。模型路径和参数都在 bat 里。
3. 服务地址 `http://127.0.0.1:18200`，OpenAI 兼容 API。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | **所有修补、测速、召回总览** |
| [docs/dflash2-passthrough-20261026.md](docs/dflash2-passthrough-20261026.md) | q3km 直通、draft 扫描、bypass/floor 细节 |
| [docs/dflash2-kvmem-fixes-20261018.md](docs/dflash2-kvmem-fixes-20261018.md) | DFlash2 × KVMem 首次修复 |
| [docs/kvmem-reselect-high-water-20261019.md](docs/kvmem-reselect-high-water-20261019.md) | 驱逐水位与 issue #6 |
| [docs/kvmem-actkv-lrfu-20261020.md](docs/kvmem-actkv-lrfu-20261020.md) | ActKV LRFU 与 LongMemEval |
| [docs/cuda-graph-calibration.md](docs/cuda-graph-calibration.md) | Graph 探针与启动数据 |
| [docs/multi-backend.md](docs/multi-backend.md) | 后端能力与启动说明 |
| [docs/multi-backend-repository.md](docs/multi-backend-repository.md) | 仓库结构与构建 |
