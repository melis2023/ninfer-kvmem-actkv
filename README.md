# KVMem + ActKV · ninfer 后端

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者。
近期ninfer更新比较频繁，可自行尝试编译，目前在qwen4 35b下，gsqiq3xs，在deepseek harness中，能够实现95+的decode，2000+的prefill，与其他引擎扔有差异。
后续会逐步同步ninfer上游，本项目扔作为研究使用。
# QWEN4 35B-8G RAM

### 8192 token MTP 测速（2026-12-20）

条件：约 8192 token 的英文长 prompt（实际 8,213–8,217 token，请求开头带随机 nonce 避免前缀缓存命中），
`max_tokens 128`、流式；MTP 3 drafts；q4 n-gram 表；rk8v4；KVMem 36834/2048。
速度取自服务日志的 `req#N done` 统计（prefill / decode），显存为 `nvidia-smi` 整卡 used 峰值
（含桌面基线）。每个模型跑两次。

启动参数（两个模型相同，仅模型文件不同）：

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 256 ^
  --expert-residency host --expert-cache-mib 750 ^
  --kv-dtype rk8v4 ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --host-kv-mib 4096 --kvmem-budget 36834 --kvmem-gen-reserve 2048 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec mtp --draft-tokens 3 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

模型文件：

- GSQ：`I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer`
- UD-IQ4_XS：`I:\model\gsq\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer`

| 模型 | model-id | prompt tokens | prefill tok/s | decode tok/s | MTP 接受率 | 整卡显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | ninfer-35b | 8,215 / 8,217 | 1,350 / 1,380 | 43.2 / 44.3 | 65.7% / 67.6% | 7,882 |
| UD-IQ4_XS | ninfer-35b | 8,213 / 8,215 | 1,330 / 1,710 | 30.4 / 32.2 | 65.7% / 58.6% | 7,498 |

两次运行依次列出；prefill 单次波动较大（IQ4 为 1,330 / 1,710），如需调整显存峰值占用，可修改budget大小，以及expert-cache-mib专家数量。

# QWEN4 35B-16G RAM

### 8192 token DFlash2 / MTP 对比（2026-12-20）

条件：约 8192 token 的英文长 prompt（实际 8,213–8,216 token，请求开头带随机 nonce 避免前缀缓存命中），
`max_tokens 128`、流式；q4 n-gram 表；rk8v4；off-stream（`--kv-resident 4096`，未启用 KVMem）。
速度取自服务日志的 `req#N done` 统计（prefill / decode），显存为 `nvidia-smi` 整卡 used 峰值
（含桌面基线）。每个模型、每种 spec 跑两次。

启动参数（DFlash2 为 `--spec dflash2 --draft-tokens 4`；MTP 对照换成
`--spec mtp --draft-tokens 3`，其余相同）：

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\workers\ninfer\infer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 256 ^
  --expert-residency host --expert-cache-mib auto ^
  --kv-dtype rk8v4 ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --kv-resident 4096 --host-kv-mib 8192 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec dflash2 --draft-tokens 4 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

模型文件：

- GSQ：`I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer`
- UD-IQ4_XS：`I:\model\gsq\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer`

| 模型 | spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 | 整卡显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 8,216 / 8,213 | 1,560 / 1,720 | 82.1 / 103.7 | 20.5% / 21.4% | 15,841 / 15,677 |
| GSQ IQ3_S | MTP 3 | 8,214 / 8,216 | 1,620 / 1,680 | 95.2 / 144.9 | 56.1% / 61.1% | 15,638 / 15,645 |
| UD-IQ4_XS | DFlash2 4 | 8,213 / 8,213 | 1,790 / 2,810 | 89.3 / 124.1 | 41.4% / 33.0% | 15,674 / 15,628 |
| UD-IQ4_XS | MTP 3 | 8,215 / 8,214 | 2,430 / 2,650 | 84.3 / 125.4 | 62.0% / 61.1% | 15,673 / 15,675 |

两次运行依次列出；128 output 较短，decode 波动较大（MTP GSQ 95.2 / 144.9）。
该配置 `--expert-cache-mib auto` + `--host-kv-mib 8192`，整卡显存接近 16 GB 上限。

# QWEN3.8 27B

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

| 模型 | 下载 | 显存 | 场景与 128K DFlash2 4 实测（32 output） | 地址 |
|---|---:|---:|---|---|
| Qwen4-35B-A3B GSQ-RCO IQ3_S + q4 表（8 GB）/ q8 表（16 GB） | 17.6 GB 工件 | 16 GB（专家在 host/disk）；8 GB 可用上方 KVMem 配方 | 速度优先；128K：rk8v4 off-stream 119.6 / kvmem 132.3 / sk4v4 142.1；128 out off-stream 171.4 tok/s | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Qwen4-35B-A3B UD-IQ4_XS + q4 表（8 GB）/ q8 表（16 GB） | 32.04 GB（2 分片） | 16 GB（专家在 host/disk）；8 GB 可用上方 KVMem 配方 | 质量优先；128K：rk8v4 off-stream 77.4 / kvmem 74.8 / sk4v4 86.3；128 out off-stream 119.8 tok/s | [unsloth](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |
| Qwen3.8-27B GSQ-RCO IQ3_S + DFlash2 | 12.94 GiB 工件 | 16 GB | 27B 通用，256K KVMem | — |

### n-gram 表推荐

| 表 | 大小 | 用途 | 地址 |
|---|---:|---|---|
| q4-ngram（IQ4_NL） | 10.7 GiB（源 11.52 GB） | **8 GB 配方默认**，更省主机内存；15,207 token / 128 out 实测接受率：GSQ DFlash2 88.4% / MTP 99.0%；IQ4 DFlash2 92.6% / MTP 99.0% | [unsloth engram](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/file/view/master/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file) |
| q8-ngram（Q8_0） | 20.3 GiB（源 21.76 GB） | **128K 固定矩阵使用**；32 out 接受率：GSQ DFlash2 85.7% / MTP 95.8%；IQ4 DFlash2 71.9%（rk8v4）/85.7%（int8）/MTP 95.8%；128 out：GSQ DFlash2 88.4%、IQ4 92.6%。15K 8 GB 配置对照 q4（q8 表 87.8 tok/s，峰值 7787 vs 7783 MiB） | [ISTA-DASLab](https://modelscope.cn/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/file/view/master/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |

两个表只影响主机内存/映射与查表，**不改变 GPU 显存峰值**；8 GB 卡优先 q4，128K 固定矩阵与 16 GB 推荐用 q8。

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

### KV 内存占用（128K，UD-IQ4_XS，build 100-gb80551b93）

新构建日志（`--expert-cache-mib auto`）可直接观测的 128K KV 占用：

| KV | 模式 | host pinned | device 块 | capacity runtime |
|---|---|---:|---:|---:|
| rk8v4 | off-stream 4096 | 1020 MiB | 80 MiB | 1.89 GiB |
| rk8v4 | off-all | — | 整段常驻 | 2.71 GiB |
| rk8v4 | kvmem 16K/2K | 1020 MiB | 143 MiB | 1.96 GiB |
| int8 | off-stream 4096 | 1320 MiB | 103 MiB | 1.95 GiB |
| int8 | off-all | — | 整段常驻 | 3.00 GiB |
| int8 | kvmem 16K/2K | 1320 MiB | 186 MiB | 2.03 GiB |
| sk4v4 | sealed | — | 整段常驻 | 2.40 GiB |
| sk4v2 | sealed | — | 整段常驻 | 2.24 GiB |
| sk2v2 | sealed | — | 整段常驻 | 2.08 GiB |

- 流式 KV（rk8v4/int8）历史始终按 `max_context` 分配在 pinned host（rk8v4 1020 MiB / int8 1320 MiB），设备内只留窗口块；`--host-kv-mib` 控制的是 `context cache | host images`，不是这块 KV。
- sealed（sk*）整段 KV 常驻设备，不能流式，也不能 KVMem；128K 下 sk2v2 设备占用最小，但 8 GB 配方仍以 rk8v4 + KVMem 为主。
- MTP draft KV 增加设备块：rk8v4 off-stream 80→320 MiB、kvmem 143→399 MiB；int8 off-stream 103→339 MiB、kvmem 186→442 MiB（MTP bf16）；默认 fp8 时 rk8v4 为 193/272 MiB。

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
