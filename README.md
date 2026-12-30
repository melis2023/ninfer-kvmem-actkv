# KVMem + ActKV · ninfer 后端

> 文档：[召回原理与 KVMem 机制](docs/kvmem-mechanism.md) · [400K LongMemEval STQ 召回测试（20/20）](docs/longmem-400k-stq.md)

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

相关链接：

- kvmem：https://github.com/kvmem/kvmem-llama.cpp
- ninfer-all：https://github.com/iamwavecut/ninfer-all
- ninfer-all 文档：https://iamwavecut.github.io/ninfer-all/

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者。

近期 ninfer 更新比较频繁，可自行尝试编译；项目仍作为研究使用，后续会逐步同步 ninfer 上游。
最新更新已加入 Muse-Glimmer-1.5-30B 支持，如需同步最新 PR 可自行编译。

## 最近更新

1. 同步 ninfer 上游至 2.1，完善 Qwen3.5 / Qwen4 / Muse-Glimmer-1.5-30B 等模型支持。
2. 完善 KVMem / ActKV（长上下文分页、工具调用锚点保留、Muse 长上下文质量优化）；新增 [召回原理与 KVMem 机制](docs/kvmem-mechanism.md) 与 [400K LongMemEval STQ 召回测试](docs/longmem-400k-stq.md)（20/20）。
3. 同步上游 2026-12-28 STQ 提速（窄矩阵/长行 decode、MoE decode 合并发射、Qwen3.5/Qwen4 共享专家合并）与转换工具 STQ proposal head 支持。
4. 补充 64K / 128K `llm_speedtest` 测速数据及 35B / Muse / 27B 推荐配置（见下）。
5. 修复bonsai 27b模型无法加载的问题。
6. Qwen3.5 / 27B KVMem 召回增强（lexical bigram + 稀有 unigram 选页与邻页平滑）、修复 KVMem 恢复字段与钩子转发、合并 Legacy prefill 消息边界碎片；256K LongMemEval（2-entry）20/20。
7. 支持 STQ（OrbitQuant）模型：Muse-Glimmer-1.5-30B OrbitQuant STQ [3.3bit](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-NInfer-all) / [4bit](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-4bit-NInfer-all)；400K LongMemEval STQ 20/20。
8. 修复 WorkBuddy 长工具调用时误报 `ModelStreamStalledError`：OpenAI Chat 带工具调用的流式请求在等待工具参数期间不再发送 `: keep-alive` SSE 注释心跳（保留连接存活检测）；同步上游 schema v3 设备路由表，新增 `--log-stats-panel graph` 终端实时吞吐图形面板。

## Qwen4 35B · 8G 配置

8G 显存卡使用 KVMem + host 专家缓存；速度取自 `llm_speedtest` 64K prompt、`max_tokens 128`、
并发 1（2026-12-21，MTP 3 drafts、q4 n-gram、rk8v4、KVMem 36864/2048），显存为整卡 used 峰值（含桌面基线）。

```bat
dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 256 ^
  --expert-residency host --expert-cache-mib 1400 ^
  --embedding-residency host --device-state-slots 0 ^
  --kv-dtype rk8v4 ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --host-kv-mib 4096 --kvmem-budget 36864 --kvmem-gen-reserve 2048 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec mtp --draft-tokens 3 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

模型文件：

- GSQ：`I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer`
- UD-IQ4_XS：`I:\model\gsq\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer`

| 模型 | prompt tokens | prefill tok/s | decode tok/s | MTP 接受率 | 显存峰值 MiB |
|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | 65,573 | 1,450 | 50.4 | 60.6% | 7,506 |
| UD-IQ4_XS | 65,573 | 1,730 | 36.2 / 39.8（两次） | 55.7% / 57.1% | 7,840 |

8G 显存吃紧（OOM）时把 `--expert-cache-mib` 降到 1200 / 1000；也可按需调整 `--kvmem-budget`。

## Qwen4 35B · 16G 配置

### 64K `llm_speedtest`

条件：64K prompt（65,573 tokens）、`max_tokens 128`、并发 1、q4 n-gram、rk8v4、off-stream
（`--kv-resident 4096`，未启用 KVMem）；DFlash2 草稿 KV 为 bf16。采样随机性会带来约 10% 波动。

```bat
dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib auto ^
  --kv-dtype rk8v4 ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --kv-resident 4096 --host-kv-mib 8192 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

MTP 对照将最后两行中的 spec 改为 `--spec mtp --draft-tokens 3`。

| 模型 | spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 | 显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 65,573 | 1,780 | 114.0 | 48.9% | 15,681 |
| GSQ IQ3_S | MTP 3 | 65,573 | 1,660 | 100.0 | 57.7% | 15,638 |
| UD-IQ4_XS | DFlash2 4 | 65,573 | 2,600 | 91.0 | 50.7% | 15,718 |

### 128K `llm_speedtest`

条件：目标输入 131072 tokens（工具 warmup 校准后实际 prompt 131,072）、`max_tokens 128`、
并发 1、`temperature 1.0`、`top_p 0.1`（2026-12-28 STQ 提速构建，rk8v4、q4 n-gram、
DFlash2 6 drafts / MTP 4 drafts；跑间波动约 ±5%）。

```bat
dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 135168 --prefill-chunk 2048 ^
  --expert-residency host --expert-cache-mib 8000 ^
  --kv-resident all --host-kv-mib 2048 --kv-dtype rk8v4 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec mtp --draft-tokens 4
```

DFlash2 模型使用 `--spec dflash2 --draft-tokens 6`。

| 模型 | spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 |
|---|---|---:|---:|---:|---:|
| UD-IQ4_XS-builtin | MTP 4 | 131,072 | 2.69k | 94.6 | 41.0%（64/156） |
| Qwen4-35B-A3B-Agentic387-UD-IQ3_XXS-dflash2-gguf | DFlash2 6 | 131,072 | 3.14k | 122.4 | 24.2%（61/252） |

输出 128 tokens 包含约 64 个 thinking tokens（`llm_speedtest` 默认请求）。

## Muse-Glimmer-1.5-30B · 16G 配置

推荐配置（512K KVMem；默认 DFlash2 4 drafts + `--lookup-ngram 4`）：

```bat
dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <muse.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id muse-glimmer ^
  --max-context 512000 --prefill-chunk 512 --kv-dtype int8 ^
  --kvmem-budget 36864 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 --kvmem-keep ^
  --vision --embedding-residency host --device-state-slots 0 ^
  --lookup-ngram 4 ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 ^
  --temperature 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
```

Muse 模型链接：

- Ora GGUF：https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF
- OrbitQuant STQ 3.3bit：https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-NInfer-all
- OrbitQuant STQ 4bit：https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-4bit-NInfer-all
- GSQ-RCO：https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
- GSQ-RCO（ModelScope）：https://modelscope.cn/models/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
- Coder393（ModelScope）：https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink

模型文件：

- STQ 3.3bit：`I:\model\Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-ninferall-v4.ninfer`
- Ora 3.1bpw：`I:\model\Muse-Glimmer-1.5-30B-Ora-3.1bpw.ninfer`
- GSQ-RCO：`Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3-XXS.ninfer`

| 测试 | 结果 |
|---|---|
| 64K 稳态 512-token decode（ignore_eos，GSQ Q3-XXS） | 56.0 tok/s，接受 304/681（44.6%） |
| 64K 召回（needle@8K，`XRAY-7391-QUARTZ`） | prompt 64,638，prefill 1,019.3 tok/s，recall ✅ |
| 512K 召回（needle@360K，`XRAY-7391-QUARTZ`） | prompt 503,657，prefill 998.9 tok/s，recall ✅ |
| 512K 启动（vision on） | 18.5s，free 262.7 MiB |
| STQ 32K spec（DFlash2 4 + lookup-ngram 4，2026-12-28） | prompt 30,186，prefill 1.72–1.76k tok/s，decode 155.7–160.2 tok/s，接受 444/450（98.7%），输出 510（答案通过） |
| STQ 128K `llm_speedtest`（DFlash2 4 + lookup-ngram 4，2026-12-28） | prompt 131,072，prefill 1.31k tok/s，decode 55.3 tok/s，接受 70/134（52.2%），输出 128（含 62 thinking） |
| STQ 400K LongMemEval（KVMem，[记录](docs/longmem-400k-stq.md)） | 20/20 |

说明：Muse 窗口化 prefill（`--kvmem-prefill-window` 默认跟随 `--kvmem-budget`，64 对齐；设 0 恢复全前缀精确 prefill）；
`--max-context` 降低到 256K 不会缩小 KVMem 设备窗口（由 `--kvmem-budget + --kvmem-gen-reserve`
决定），要省显存需调 budget/reserve、`--prefill-chunk` 或 `--vision`。

## Qwen3.8 27B 配置

16G 显存下 128K/256K 推荐使用 KVMem；`--device-state-slots 0` 可释放约 186.8 MiB 显存：

```bat
dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe I:\model\gsq\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.ninfer ^
  --host 127.0.0.1 --port 18200 --model-id ninfer-27b ^
  --max-context 262144 --prefill-chunk 512 ^
  --kvmem-budget 36864 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 --kvmem-keep ^
  --device-state-slots 0 --kv-dtype int8 ^
  --spec mtp --draft-tokens 3
```

带 DFlash2 的 27B 工件可将最后一行改为 `--spec dflash2 --draft-tokens 4`。

128K `llm_speedtest`（2026-12-28 STQ 提速构建，prompt 131,072、`max_tokens 128`、并发 1、temperature 1.0 / top_p 0.1）：

| spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 |
|---|---:|---:|---:|---:|
| MTP 3 | 131,072 | 878.8 | 53.5 | 40.0%（54/135） |

历史召回结果：256K NIAH 33/33、256K 跨工具 `send_alert` 14/14、128K/256K 三针 3/3、
LongMemEval 54/60（ActKV）、Agent 220K 30/30 逐轮工具召回。

## 文档

- [docs/kvmem-mechanism.md](docs/kvmem-mechanism.md)：召回原理与 KVMem 机制
- [docs/longmem-400k-stq.md](docs/longmem-400k-stq.md)：400K LongMemEval STQ 召回测试（20/20）
- [docs/CHANGELOG.md](docs/CHANGELOG.md)：详细修改与基准记录
- [docs/multi-backend.md](docs/multi-backend.md)：后端能力与启动说明
- [docs/architecture.md](docs/architecture.md)：架构说明
- [backends/ninfer/docs/README.md](backends/ninfer/docs/README.md)：ninfer 引擎文档
