# KVMem + ActKV · ninfer 后端

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者。
近期ninfer更新比较频繁，可自行尝试编译，目前在qwen4 35b下，gsqiq3xs，在deepseek harness中，能够实现95+的decode，2000+的prefill，与其他引擎扔有差异。
后续会逐步同步ninfer上游，本项目扔作为研究使用。

**完整修补记录见 [docs/CHANGELOG.md](docs/CHANGELOG.md)。**

## Qwen4-35B-A3B 支持（2026-12-07）

### 速度

RTX 5060 Ti 16 GB + 32 GB 系统内存。

#### 128K 固定测试（124,104 prompt / 32 output，2026-12-18）

测试配置：RTX 5060 Ti 16 GB + 32 GB 系统内存，124,104 token 固定 prompt（`p124k.txt`），
输出 32 个 token，`--max-context 131072 --prefill-chunk 1024 --expert-cache-mib auto`，q8 表。
seal 模式为 `--kv-resident all`；rk8v4/int8 为 `--kv-resident 4096 --host-kv-mib 2048`；
MTP 为 3 drafts、`--mtp-kv-dtype bf16`。`prefill` / `decode` 为 CLI 日志值，decode 为单次运行
（32 token，约 8 轮），波动约 ±10 tok/s。`device KV` 为 `gpu sequence used`，`KV payload` 为
`kv cache payload`。

**Seal（sealed KV：sk4v4 / sk4v2 / sk2v2）**

sealed 必须整段 KV 常驻显存：不接受 `--kv-resident`、`--host-kv-mib`、`--kvmem`，
下表均未传这些参数（等价于 `--kv-resident all` 的常驻语义）。

| KV | 模型 | prefill | decode | device KV | KV payload |
|---|---|---:|---:|---:|---:|
| sk4v4 | UD-IQ4_XS | 1.87k | 71.1 | 1.04 GiB | 824.0 MiB |
| sk4v2 | UD-IQ4_XS | 2.07k | 96.6 | 904.3 MiB | 664.0 MiB |
| sk2v2 | UD-IQ4_XS | 2.10k | 91.0 | 744.3 MiB | 504.0 MiB |
| sk4v4 | GSQ IQ3_S | 2.63k | 119.2 | 1.04 GiB | 824.0 MiB |
| sk4v2 | GSQ IQ3_S | 2.73k | 45.8 | 904.3 MiB | 664.0 MiB |
| **sk2v2** | **GSQ IQ3_S** | 2.75k | **135.6** | 744.3 MiB | 504.0 MiB |

**rk8v4**

| KV | 模型 | --kv-resident | prefill | decode | device KV | KV payload |
|---|---|---:|---:|---:|---:|---:|
| rk8v4 | UD-IQ4_XS | 4096 | 1.81k | **71.1** | 496.5 MiB | 256.7 MiB |
| rk8v4 | UD-IQ4_XS | all | 2.10k | 67.0 | 1.35 GiB | 1.12 GiB |
| rk8v4 | GSQ IQ3_S | 4096 | 2.26k | 68.5 | 496.5 MiB | 256.7 MiB |
| rk8v4 | GSQ IQ3_S | all | 1.98k | 48.3 | 1.35 GiB | 1.12 GiB |

**int8**

| KV | 模型 | --kv-resident | prefill | decode | device KV | KV payload |
|---|---|---:|---:|---:|---:|---:|
| int8 | UD-IQ4_XS | 4096 | 1.77k | 36.5 | 534.1 MiB | 294.3 MiB |
| int8 | UD-IQ4_XS | all | 1.83k | 48.4 | 1.65 GiB | 1.42 GiB |
| int8 | GSQ IQ3_S | 4096 | 2.26k | **59.5** | 534.1 MiB | 294.3 MiB |
| int8 | GSQ IQ3_S | all | 1.96k | 49.9 | 1.65 GiB | 1.42 GiB |

**MTP 3（draft KV bf16）：sealed（--kv-resident all）**

| KV | 模型 | prefill | decode |
|---|---|---:|---:|
| sk4v4 | UD-IQ4_XS | 1.93k | 67.0 |
| sk4v4 | GSQ IQ3_S | 2.54k | 76.3 |
| sk4v2 | UD-IQ4_XS | 1.96k | 90.9 |
| sk4v2 | GSQ IQ3_S | 2.56k | 40.7 |
| sk2v2 | UD-IQ4_XS | 1.97k | 95.9 |
| sk2v2 | GSQ IQ3_S | 2.57k | 108.9 |

**MTP 3（draft KV bf16）：rk8v4 / int8（--kv-resident 4096）**

| KV | 模型 | prefill | decode |
|---|---|---:|---:|
| rk8v4 | UD-IQ4_XS | 1.74k | 66.3 |
| rk8v4 | GSQ IQ3_S | 2.16k | 57.3 |
| int8 | UD-IQ4_XS | 1.69k | 39.4 |
| int8 | GSQ IQ3_S | 2.17k | 56.4 |

`--kv-resident 4096` 与 `all` 的差异（rk8v4/int8 可流式，sealed 不可）：

- device KV 降低 63-68%（如 rk8v4 1.35 GiB → 496.5 MiB）。
- decode 持平或更好：4096 只把最近 4096 位置留在设备上，all 则整段常驻。
- sealed 不能选 4096，必须全部常驻；它的 KV payload 最小（sk2v2 504.0 MiB）。

具体参数差异：

- sealed：`--kv-dtype sk4v4|sk4v2|sk2v2`，不传 `--kv-resident` / `--host-kv-mib` / `--kvmem`；
  MTP 草稿 KV 自动使用 `unsealed_kv_storage` 的 rk4v4。
- rk8v4：`--kv-dtype rk8v4`，可配 `--kv-resident 4096|all`、`--host-kv-mib`、`--kvmem`。
- int8：`--kv-dtype int8`，同上。

质量对比（PPL/KL）与 WebUI HTML 对比尚未在最新 sealed 参数下重测；sealed 的数值正确性
目前由 `ninfer_kv_sealed_test`（FP64 oracle）保证。

**HTML 生成：不限输出（2026-12-18，WebUI 接口）**

GSQ-RCO IQ3_S，`--kv-dtype sk4v4 --kv-resident all --prefill-chunk 1024 --expert-cache-mib auto`，
q8 表，`--max-context 262144`；请求不传 `max_tokens`、不传 `ignore_eos`、不传 `reasoning_effort`
（服务端默认 xhigh），等模型自行停止。`output` 为完成 token 数（含思考），`accept` 为草稿接受比例。

| KV | spec | output | decode | accept | 耗时 | HTML |
|---|---|---:|---:|---:|---:|---:|
| sk4v4 | DFlash2 4 | 30,794 | 86.0 | 19,589/44,824 (43.7%) | 359.1 s | 17.3 KB |
| sk4v4 | MTP 3 | 26,578 | 80.8 | 17,172/28,221 (60.8%) | 329.3 s | 15.0 KB |
| rk8v4 | DFlash2 4 | 24,166 | 85.3 | 15,253/35,652 (42.8%) | 284.0 s | 15.1 KB |
| rk8v4 | MTP 3 | 53,518 | **91.1** | 34,881/55,914 (62.4%) | 588.4 s | 17.4 KB |
| int8 | DFlash2 4 | 26,749 | **92.5** | 16,727/40,088 (41.7%) | 289.6 s | 18.7 KB |
| int8 | MTP 3 | 36,590 | 90.7 | 23,587/39,012 (60.5%) | 403.9 s | 15.5 KB |

六次都以 `finish_reason: stop` 自行结束（xhigh 思考约 4.7-11 万字符后才写 HTML）。decode 在 80.8-92.5 tok/s：DFlash2 的接受率约 42-44%，MTP 约 61-63%，不同 KV 格式之间的差别小于输出长度的差别。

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

| 场景 | 模型 | KV | spec | decode（128K） |
|---|---|---|---:|---:|
| 最省 KV | UD-IQ4_XS | sk2v2 | DFlash2 4 | 91.0 |
| 最省 KV | GSQ IQ3_S | sk2v2 | DFlash2 4 | **135.6** |
| 经典量化 | UD-IQ4_XS | rk8v4（4096） | DFlash2 4 | **71.1** |
| 经典量化 | GSQ IQ3_S | rk8v4（4096） | DFlash2 4 | 68.5 |

#### 8 GB 显卡推荐参数（KVMem）

8 GB 卡上，权重和专家缓存占满显存，长上下文靠 KVMem：完整 KV 历史放 host，GPU 只留
`budget + gen reserve` 的窗口，省下的显存给 MoE 专家。实测在 RTX 5060 Ti 16 GB 上用
nvidia-smi 峰值验证整卡显存（含桌面约 1 GiB），均不超过 8 GiB。

```bat
workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer" ^
  --host 127.0.0.1 --port 8080 --api-key sk123 --model-id ninfer-35b ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --ngram-residency disk ^
  --max-context 262144 ^
  --prefill-chunk 256 ^
  --expert-residency host ^
  --expert-cache-mib 800 ^
  --kv-dtype rk8v4 ^
  --spec mtp --draft-tokens 3 ^
  --kvmem-budget 16384 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288
```

要点：

- `--kvmem-budget 16384 --kvmem-gen-reserve 2048`：B+R 的设备窗口，历史 KV 在 host。
- `--kvmem-host-mib 12288`：host 归档 KV 预算。
- `--expert-cache-mib 800`：专家缓存严格计入上限（ExpertBudget）。
- `--prefill-chunk 256`：工作区随 chunk 增长，256 是 8 GB 内的关键折中。
- `--max-context 262144`：上下文可以开到 256K，KV 在 host，不会撑爆显存。
- 想更快可以加大 `--expert-cache-mib`（decode 提升最明显），但要相应减小 chunk 或上下文。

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

128K 同一配置下的实测 KV 占用（UD-IQ4_XS）：

| | `int8` | `rk8v4` | `sk4v4` | `sk4v2` | `sk2v2` |
|---|---:|---:|---:|---:|---:|
| KV payload（全部常驻） | 1.42 GiB | 1.12 GiB | 824.0 MiB | 664.0 MiB | **504.0 MiB** |
| device KV（全部常驻） | 1.65 GiB | 1.35 GiB | 1.04 GiB | 904.3 MiB | **744.3 MiB** |
| KV payload（`--kv-resident 4096`） | 294.3 MiB | 256.7 MiB | 不支持 | 不支持 | 不支持 |

rk8v4/int8 可流式（`--kv-resident 4096`），sealed 必须整段常驻；
sealed 的 payload 最小，但不能像 rk8v4/int8 一样把历史 KV 放到 host。

### 召回

| 测试 | 结果 |
|---|---|
| 256K NIAH，33 针 | **33/33**（同轮 / 终轮严格 / 并集） |
| 256K 跨工具 `send_alert` | **14/14** |
| 256K 三针（5% / 50% / 95%） | **3/3** |
| 128K NIAH（5% / 50% / 95%） | **3/3** |
| LongMemEval 54 题 | **54/60**（ActKV） |
| Agent 220K | **30/30** 逐轮工具召回 |

### 8 GB 显卡（KVMem）

RTX 5060 Ti 16 GB，8 GB 显存上限配置（`--max-context 262144 --prefill-chunk 256
--expert-cache-mib 800 --kv-dtype rk8v4 --spec mtp --draft-tokens 3
--kvmem-budget 16384 --kvmem-gen-reserve 2048`），15,408 token prompt，128 输出：

| 模型 | prefill | decode | MTP 接受率 | 整卡峰值 |
|---|---:|---:|---:|---:|
| **GSQ IQ3_S** | 1.20k | **52.3** | 69.7% | 7.74 GiB |
| UD-IQ4_XS | 841.5 | 38.5 | 70.7% | 7.47 GiB |

同配置的参数扫描（GSQ，单次测量，波动约 ±10%）：

| KV/上下文变体 | prefill | decode |
|---|---:|---:|
| rk8v4，128K 上下文 | 1.19k | 51.6 |
| rk8v4，256K 上下文 | 1.20k | 52.3 |
| sk4v4，256K 上下文 | 1.31k | 48.1（峰值 8.74 GiB，超出 8 GB） |
| budget 32K，缓存 800 | 993.1 | 41.7 |
| budget 16K，缓存 850 | 1.05k | 48.0 |

## 快速开始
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
