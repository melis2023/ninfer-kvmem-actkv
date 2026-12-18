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

#### 128K 固定测试（124,223 prompt / 32 output，2026-12-18 重测）

127K 固定词表 prompt（`speedtest-127k.json`，124,223 token），输出 32，单并发。
`prefill` / `decode` 为 CLI 汇总值，`accept` 为 DFlash2 草稿接受率（4 drafts）。
UD-IQ4_XS，RTX 5060 Ti 16 GB + 32 GB 系统内存，host experts `--expert-cache-mib 8000`，
`--max-context 131072 --prefill-chunk 2048`，q8 表。

**Sealed KV（最新参数：sk4v4 / sk4v2 / sk2v2，独立分类）**

sealed 必须整段 KV 常驻设备：不接受 `--kv-resident`、`--host-kv-mib`、`--kvmem`。
下表不传这些参数（等价于 `--kv-resident all` 的常驻语义）。

| KV | prefill | decode | device KV（序列 state） | KV payload |
|---|---:|---:|---:|---:|
| sk4v4 | 2.24k | 46.7 | 1.04 GiB | 824.0 MiB |
| sk4v2 | **2.45k** | 47.3 | 904.3 MiB | 664.0 MiB |
| **sk2v2** | 2.13k | 58.3 | **744.3 MiB** | **504.0 MiB** |

**经典量化 KV（int8 / rk8v4，可流式）**

| KV | --kv-resident | prefill | decode | device KV | KV payload |
|---|---|---:|---:|---:|---:|
| rk8v4 | all | 2.05k | **65.1** | 1.35 GiB | 1.12 GiB |
| rk8v4 | 4096 | 2.02k | 65.3 | **496.5 MiB** | **256.7 MiB** |
| int8 | all | 1.83k | 45.6 | 1.65 GiB | 1.42 GiB |
| int8 | 4096 | 1.97k | 47.8 | **534.1 MiB** | **294.3 MiB** |

`--kv-resident 4096` 与 `all` 的差异：

- rk8v4：device KV 从 1.35 GiB 降到 496.5 MiB（省 63%），decode 持平（65.1 vs 65.3）。
- int8：device KV 从 1.65 GiB 降到 534.1 MiB（省 68%），decode 反而略高（47.8 vs 45.6）。
  短生成下差异在波动范围内，主要收获取自显存。
- 4096 只把最近 4096 个位置留在设备上，其余从 host KV 按查询读取；更适合长上下文与多并发。

**普通解码（无 spec，128 token，16K 上下文）**

| KV | prefill | decode |
|---|---:|---:|
| int8 | 54.7 | 48.5 |
| rk8v4 | 55.0 | 57.7 |
| sk4v4 | 54.7 | 57.1 |

具体参数差异：

- sealed：`--kv-dtype sk4v4|sk4v2|sk2v2`，不传 `--kv-resident` / `--host-kv-mib` / `--kvmem`；
  MTP 草稿 KV 自动使用 `unsealed_kv_storage` 的 rk4v4。
- rk8v4：`--kv-dtype rk8v4`，可配 `--kv-resident N|all`、`--host-kv-mib`、`--kvmem`。
- int8：`--kv-dtype int8`，同上可流式。

注意：短样本的接受率与 decode 有运行间波动，只看同一表内的相对排序。

#### KV 内存占用（16K，实测）

| KV | KV payload | 每 token | 相对 BF16 | 序列 state（含 GDN 与 indexer） |
|---|---:|---:|---:|---:|
| BF16 | 336.1 MiB | 21.0 KiB | 1.00× | 419.9 MiB |
| int8 | 181.1 MiB | 11.3 KiB | 0.54× | 264.9 MiB |
| rk8v4 | 143.6 MiB | 9.0 KiB | 0.43× | 227.4 MiB |
| nvfp4 | 106.1 MiB | 6.6 KiB | 0.32× | 189.9 MiB |
| sk4v4（sealed） | 103.0 MiB | 6.4 KiB | 0.31× | 189.3 MiB |
| sk4v2（sealed） | 83.0 MiB | 5.2 KiB | 0.25× | 169.3 MiB |
| **sk2v2（sealed）** | **63.0 MiB** | **3.9 KiB** | **0.19×** | **149.3 MiB** |

同一配置（16K、单序列、q4 表、host experts）下的 CLI 汇总：`kv cache payload` 与
`gpu sequence used`。sealed 页按 64 行整页封存，另需每序列的 INT8 edge store
（`sealed_kv_edge_role_bytes`，随层数与 KV heads 增加）。
MTP 草稿 KV 另算，sealed 时使用 `unsealed_kv_storage` 的 rk4v4 行。

结论：

- KV 最省的是最新 sealed 参数 **sk2v2**（63 MiB），约为 BF16 的 19%、rk8v4 的 44%。
- 速度上 sealed 与经典量化同样快或更快（16K 512-token DFlash2 4：sk2v2 83.3，sk4v2 80.5，
  sk4v4 78.6，rk8v4 71.7，int8 62.4 tok/s 解码）。
- sealed 不支持流式 KV（`--kv-resident` 会报错），必须整段常驻设备。

> **Sealed KV 来源**：sk4v4/sk4v2/sk2v2 移植自
> [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) 的 sealed KV cache
> （方法参考 SealKV，[arXiv:2612.02036](https://arxiv.org/abs/2612.02036)），
> 文档见 [sealed-kv.md](backends/ninfer/docs/maintainer/sealed-kv.md)。

#### GSQ-RCO IQ3_S 对比（16K 上下文，512 token，DFlash2 4）

同一配置下的 GSQ-RCO IQ3_S（速度优先工件，`I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer`）。

| KV | prefill | decode | accept | KV payload |
|---|---:|---:|---:|---:|
| sk4v4 | 90.8 | 91.3 | 31.2% | 86.9 MiB |
| sk4v2 | 106.3 | 93.7 | 30.8% | 66.9 MiB |
| **sk2v2** | 105.0 | **97.5** | **33.4%** | **46.9 MiB** |
| rk8v4 | 103.5 | 93.9 | 31.2% | 127.5 MiB |
| int8 | **106.8** | 93.2 | 30.5% | 165.0 MiB |

GSQ 比 UD-IQ4_XS 快约 15-20%（同样显存下 IQ3_S 更小），但质量低于 IQ4_XS，按质量/速度取舍。
GSQ 工件只带 n-gram 配置，需显式传 `--ngram-table`；Qwen4 的 DFlash2 不支持 ngram copy proposals。

#### 4K KV 质量对比（待重测）

旧的 PPL / KL / Top-1 表针对已删除的旧 seal 参数与经典量化混合测得。sealed 格式改用
新的内核与页布局，当前构建尚未统一重测；sealed 的数值正确性目前由 `ninfer_kv_sealed_test`
（FP64 oracle、所有格式与 128/256 头维）保证。重测命令：

```bat
ninfer-perplexity "<model.ninfer>" --kv-dtype sk4v4 --context 4096 --stride 2048
```

#### WebUI · 鹈鹕骑车 HTML（xhigh）

旧的完整 HTML 对比针对已删除的旧 seal 参数测得，已作废。最新 sealed 参数下该场景尚未重测；
短 prompt 的 prefill 由固定开销主导，主要看 decode 与 xhigh 的思考长度。

### 启动命令

#### 35B · DFlash2 4（推荐，sealed KV）

**UD-IQ4_XS + q4（sk4v4，sealed）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\start-moe-qwen4-35b-iq4-sk4v4-dflash2.bat
```

或直接：

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 65536 --prefill-chunk 1024 ^
  --expert-residency host --expert-cache-mib 8192 ^
  --kv-dtype sk4v4 ^
  --ngram-table "I:\model\q4km\q8-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --spec dflash2 --draft-tokens 4
```

**经典量化（rk8v4，可流式 KV）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype rk8v4 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec dflash2 --draft-tokens 4
```

#### 35B · MTP 3（草稿 KV bf16）

**UD-IQ4_XS + q4（rk8v4）：**

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe ^
  "I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident 8192 --kv-dtype rk8v4 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.1 --top-k 20 --min-p 0.0 --presence-penalty 0.0 ^
  --spec mtp --draft-tokens 3 --mtp-kv-dtype bf16
```

#### 35B 配置选择

| 场景 | 模型 | KV | spec | decode（128K 固定测试） |
|---|---|---|---:|---:|
| 最省 KV · DFlash2 | UD-IQ4_XS | sk2v2 | DFlash2 4 | 58.3 |
| 均衡 · DFlash2 | UD-IQ4_XS | sk4v2 | DFlash2 4 | 47.3 |
| 高质量 · DFlash2 | UD-IQ4_XS | sk4v4 | DFlash2 4 | 46.7 |
| 经典量化 · DFlash2 | UD-IQ4_XS | rk8v4 | DFlash2 4 | **65.1** |
| 经典量化 · DFlash2 | UD-IQ4_XS | int8 | DFlash2 4 | 45.6 |

- sealed（sk4v4/sk4v2/sk2v2）必须整段 KV 常驻设备：不能配 `--kv-resident`、`--host-kv-mib` 或 `--kvmem`。
- rk8v4/int8 可配 `--kv-resident 4096`（显存省 63-68%，速度持平）或 `all`。
- 16 GB 卡上专家缓存是解码速度的关键（2 GiB 时约 25 tok/s，8 GiB 时约 58-79 tok/s）。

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
| Qwen4-35B-A3B GSQ-RCO IQ3_S + q4 表 | 17.6 GB 工件 | 16 GB（专家在 host/disk） | 速度优先，128K；16K DFlash2 4：sk2v2 97.5 / sk4v4 91.3 tok/s | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Qwen4-35B-A3B UD-IQ4_XS + q4 表 | 32.04 GB（2 分片） | 16 GB（专家在 host/disk） | 质量优先，128K；128K DFlash2 4：sk2v2 58.3 / rk8v4 65.1 tok/s | [unsloth](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 | 12.94 GiB 工件 | 16 GB | 27B 通用，256K KVMem | — |

### n-gram 表推荐

| 表 | 大小 | 用途 | 地址 |
|---|---:|---|---|
| q4-ngram（IQ4_NL） | 10.7 GiB（源 11.52 GB） | **默认**；16K DFlash2 4 实测接受率：sk2v2 35.1% / sk4v4 35.0% / sk4v2 33.7% / rk8v4 31.9% / int8 31.5% | [unsloth engram](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/file/view/master/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file) |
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

| | `nvfp4` | `rk8v4` | `sk4v4`（sealed） | `sk2v2`（sealed） |
|---|---:|---:|---:|---:|
| 16K KV payload | 106.1 MiB | 143.6 MiB | 103.0 MiB | **63.0 MiB** |
| 16K 序列 state | 189.9 MiB | 227.4 MiB | 189.3 MiB | **149.3 MiB** |
| DFlash2 4 decode（16K） | 未测 | 71.7 tok/s | 78.6 tok/s | **83.3 tok/s** |
| 接受率 | 未测 | 31.9% | 35.0% | **35.1%** |

`nvfp4` 是 16 GB 卡默认；`rk8v4` 的 key 保持 INT8，可流式 KV；最新 sealed 参数
`sk4v4/sk4v2/sk2v2` 的页按 4/2 bits 封存，payload 最小但不支持流式 KV，长上下文必须整段驻留设备。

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
