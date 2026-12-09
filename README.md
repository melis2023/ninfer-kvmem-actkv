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

RTX 5060 Ti 16 GB + 32 GB 系统内存，`--max-context 131072`，host experts，`--expert-cache-mib 8000`，
`--host-kv-mib 2048`，`--prefill-chunk 2048`。

#### 短/中上下文（0.5–8K prompt / 128 output，2026-12-09）

llm_speedtest v3 口径：prompt 512–8192 token（step 512，9 档），输出 128，单并发，
temperature 1.0 / top_p 0.1。`prefill` / `decode` 为 9 档平均，`decode 8K` 是最长档。
数据用默认 device profile 测得，下方 A/B 对比显式 `off` 与默认的差异。

**GSQ-RCO IQ3_S + q4 表（IQ4_NL）**

| KV | spec | prefill 平均 | decode 平均 | decode 8K | accept |
|---|---|---:|---:|---:|---:|
| rk8v4 | MTP 3 | 1,959 | 78.4 | 83.4 | 51.6% |
| rk8v4 | DFlash2 4 | 1,994 | 99.8 | 113.1 | 46.2% |
| int8 | MTP 3 | 1,994 | 85.6 | 90.5 | 58.9% |
| int8 | DFlash2 4 | 1,993 | 100.9 | 103.2 | 47.9% |

**GSQ-RCO IQ3_S + q8 表（Q8_0）**

| KV | spec | prefill 平均 | decode 平均 | decode 8K | accept |
|---|---|---:|---:|---:|---:|
| rk8v4 | MTP 3 | 1,676 | 81.4 | 87.5 | 55.1% |
| rk8v4 | DFlash2 4 | 1,970 | 97.4 | 116.3 | 45.7% |
| int8 | MTP 3 | 1,900 | 80.5 | 70.9 | 56.3% |
| int8 | DFlash2 4 | 1,929 | 90.6 | 75.7 | 43.0% |

**UD-IQ4_XS + q4 表（IQ4_NL）**

| KV | spec | prefill 平均 | decode 平均 | decode 8K | accept |
|---|---|---:|---:|---:|---:|
| rk8v4 | MTP 3 | 1,292 | 64.2 | 61.2 | 51.1% |
| rk8v4 | DFlash2 4 | 1,294 | 67.9 | 51.2 | 39.7% |
| int8 | MTP 3 | 1,270 | 68.3 | 63.1 | 55.2% |
| int8 | DFlash2 4 | 1,346 | 73.3 | 73.7 | 42.5% |

**UD-IQ4_XS + q8 表（Q8_0）**

| KV | spec | prefill 平均 | decode 平均 | decode 8K | accept |
|---|---|---:|---:|---:|---:|
| rk8v4 | MTP 3 | 1,193 | 64.1 | 61.8 | 53.7% |
| rk8v4 | DFlash2 4 | 1,300 | 73.9 | 63.5 | 45.7% |
| int8 | MTP 3 | 1,233 | 63.8 | 49.8 | 54.2% |
| int8 | DFlash2 4 | 1,194 | 67.9 | 55.1 | 44.5% |

#### 长上下文（127K prompt / 800 output）

127,039 token 档案摘要，800 output，q4 表：

| 模型 | spec | prefill | decode | accept | 总时间 |
|---|---|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 2.26k | **78.3 tok/s** | 48.3% | 66.6 s |
| GSQ IQ3_S | MTP 3 | 2.03k | 67.3 tok/s | 62.1% | 74.5 s |
| UD-IQ4_XS | DFlash2 4（greedy，调参后） | 1.88k | **85.4 tok/s** | 74.9% | 77.2 s |
| UD-IQ4_XS | MTP 4 | 1.66k | 69.4 tok/s | 79.0% | 88.0 s |

鹈鹕骑车 HTML（189 prompt / 30,069 output，xhigh）：UD-IQ4_XS + MTP 3，decode 65.1 tok/s。

#### device profile 显式 off vs 默认（UD-IQ4_XS + q4，0.5–8K 平均）

| KV | spec | off | 默认 | 差异 |
|---|---|---:|---:|---:|
| rk8v4 | MTP 3 | 64.7 | 65.4 | +1.0% |
| rk8v4 | DFlash2 4 | 70.0 | 70.3 | +0.4% |
| int8 | MTP 3 | 68.5 | 64.6 | -5.7% |
| int8 | DFlash2 4 | 69.1 | 74.1 | +7.3% |

`默认` 对 rk8v4 稳定小幅提升（prefill 约 +2%）；int8 两组波动较大，按单次测量看待。
完整 9 档明细见 [docs/performance/qwen4-35b-speedtest-2026-12-09.md](docs/performance/qwen4-35b-speedtest-2026-12-09.md)。

GSQ IQ3_S 的专家主体在 pinned host 内存和磁盘，
GPU 只保留权重与 KV runtime，16 GB 卡可以跑 128K。

### 启动命令

35B（GSQ-RCO IQ3_S + q4 表 + DFlash2 4，实测最快；模型路径按你转换后的工件替换）：

```bat
I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe ^
  "I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.ninfer" ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b --api-key sk123 ^
  --max-context 131072 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 --host-kv-mib 2048 ^
  --kv-resident all --kv-dtype rk8v4 ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --temperature 0.9 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec dflash2 --draft-tokens 4 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

35B 质量优先（UD-IQ4_XS + q4 表）：模型换成
`I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer`，spec 用
`--spec dflash2 --draft-tokens 4`，其余参数不变。

#### UD-IQ4_XS 最佳参数（RTX 5060 Ti 16 GB + 32 GB 系统内存，q4 表）

| 场景 | KV | expert cache | prefill chunk | decode |
|---|---|---:|---:|---:|
| **长上下文 / 通用** | **rk8v4** | **8000** | **2048** | **85.4（127K）** |
| 短上下文为主 | int8 | 9500 | 2048 | 76.8（0.5–8K） |

- `--spec dflash2 --draft-tokens 4`；MTP 4/5、DFlash2 5/6、`--draft-min-p 0.6` 都更慢
- `--prefill-chunk 4096` 明显下降（int8 74.9→66.8，rk8v4 70.7→63.0），保持 2048
- int8 的 128K KV runtime 是 3.25 GiB，比 rk8v4 的 2.96 GiB 更大，长上下文反而更慢

27B（GSQ-RCO IQ3_S + DFlash2 4，256K KVMem）：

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
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS + q4 表 | 15.54 GB | 16 GB（专家在 host/disk） | **默认推荐**，128K；DFlash2 99.8（8K）/ 78.3（127K，IQ3_S 实测） | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Qwen4-35B-A3B UD-IQ4_XS + q4 表 | 32.04 GB（2 分片） | 16 GB（专家在 host/disk） | 质量优先，128K；DFlash2 70.7（8K）/ 85.4（127K，greedy） | [unsloth](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 | 12.94 GiB 工件 | 16 GB | 27B 通用，256K KVMem | — |

### n-gram 表推荐

| 表 | 大小 | 用途 | 地址 |
|---|---:|---|---|
| q4-ngram（IQ4_NL） | 10.7 GiB（源 11.52 GB） | **默认**，GSQ / UD-IQ4_XS 共用；127K MTP 3：GSQ accept 62.1%，UD-IQ4_XS 85.0% | [unsloth engram](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/file/view/master/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file) |
| q8-ngram（Q8_0） | 20.3 GiB（源 21.76 GB） | 高精度对照；127K 下 GSQ accept 62.5%，decode 约低 8 tok/s；0.5–8K 下也略慢于 q4 | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/file/view/master/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |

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
