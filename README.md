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

## 显存推荐参数（2026-12-20 实测，build 100-gb80551b93）

以下参数均在 RTX 5060 Ti 16 GB + 32 GB 系统内存、build `100-gb80551b93` 上实测。
`workers\ninfer\ninfer-serve.exe` 与 `build-backends\ninfer\apps\ninfer-serve.exe` 为同一构建
（SHA256 一致，`--version` 报告 `untagged+ninfer-actkv-1.8-100-gb80551b93`）。
整卡峰值由 `nvidia-smi` 连续采样得到，包含桌面/空闲基线（本次 390-442 MiB）。

### 8 GB 显卡推荐参数（KVMem）

8 GB 卡上权重和专家缓存占显存，256K 上下文靠 KVMem：KV 历史放 host，GPU 只留
`budget + gen reserve` 的设备窗口，省下的显存给 MoE 专家。推荐配置实测整卡峰值均不超过 8 GiB（8192 MiB）。

```bat
workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer" ^
  --host 127.0.0.1 --port 8080 --api-key sk123 --model-id ninfer-35b ^
  --ngram-table "I:\model\q4km\q4-ngram.ninfer" ^
  --ngram-residency disk ^
  --max-context 262144 ^
  --prefill-chunk 256 ^
  --expert-residency host ^
  --expert-cache-mib 1024 ^
  --kv-dtype rk8v4 ^
  --spec mtp --draft-tokens 3 ^
  --kvmem-budget 16384 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288
```

要点：

- `--kvmem-budget 16384 --kvmem-gen-reserve 2048`：设备窗口 B+R=18,432 位置（256K 中只把窗口内块留显存）；`gen_reserve` 同时是 prefill chunk 上限，`chunk` 不能超过它。
- `--kvmem-host-mib 12288`：保留以兼容 27B 等模型；当前 Qwen4-35B 路径未使用该开关，host images 预算由 `--host-kv-mib` 控制（kvmem 模式未传时显示默认 8.00 GiB，传入 2048 则 2.00 GiB）。
- `--expert-cache-mib 1024`：实测 GSQ/IQ4 配置整卡峰值 7.09-7.60 GiB；若桌面显存占用高于本机，回退 800 MiB（峰值 6.72-7.44 GiB）。
- `--prefill-chunk 256`：工作区随 chunk 增长；512 时整卡峰值 8.31 GiB，超出 8 GiB，256 是 8 GB 内的关键折中。
- `--max-context 262144`：上下文可开到 256K，KV 留在 host/窗口内，不撑爆显存。
- q4 n-gram 表（源 11.52 GB）比 q8 表（源 21.76 GB）省主机内存，显存峰值不变（15K 测试 7787 vs 7783 MiB）。
- `--expert-dma-share` 用默认 `auto`（设 0 会明显降速）；`--gdn-state-fp16` 收益不稳定，按需开启（见下文 128K 对照）。想更快可以加 `--expert-cache-mib`（需同步减小 chunk/上下文保持上限）。

**8 GB 实测：15,207 token prompt / 128 output（q4 表、256K 上下文、chunk 256、cache 1024）**

| 模型 | spec | prefill | decode | 接受率 | cache MiB | 整卡峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| **GSQ IQ3_S** | DFlash2 4 | 1.48k | **83.9** | 99/112 (88.4%) | 1024 | 7783（7.60 GiB） |
| GSQ IQ3_S | MTP 3 | 1.42k | 69.0 | 95/96 (99.0%) | 1024 | 7567（7.39 GiB） |
| UD-IQ4_XS | DFlash2 4 | 1.86k | 49.1 | 100/108 (92.6%) | 1024 | 7511（7.33 GiB） |
| UD-IQ4_XS | MTP 3 | 1.78k | 48.9 | 95/96 (99.0%) | 1024 | 7263（7.09 GiB） |

`--expert-cache-mib 800` 重复对照（两次）：GSQ DFlash2 75.3/77.8、MTP 61.4/62.3；
IQ4 DFlash2 51.7/51.3、MTP 44.5/44.5 tok/s；整卡峰值 6883-7619 MiB。
缓存从 800 提到 1024：GSQ 约 +8-12%，IQ4 MTP 约 +10%；IQ4 DFlash2 为 49.1 vs 51.3-51.7（-4%~-5%，视为噪声）。

参数扫描（GSQ IQ3_S + rk8v4 + DFlash2 4，15,207 prompt / 128 output，q4 表；
除注明外为 256K 上下文、chunk 256、cache 1024、budget 16K/2K）：

| 变体 | prefill | decode | 整卡峰值 MiB | 说明 |
|---|---:|---:|---:|---|
| 推荐基准 | 1.48k | 83.9 | 7783 | 在 8 GiB 内 |
| `--max-context 131072` | 1.48k | 81.6 | 7521 | 省 262 MiB，可用 |
| `--kvmem-budget 32768` | 1.48k | 81.1 | 7911 | 仍在 8 GiB 内，收益不大 |
| `--prefill-chunk 512` | 2.03k | 80.7 | **8511** | 超出 8 GiB（8.31 GiB） |
| `--kv-dtype int8` | 1.59k | 81.4 | 7881 | 峰值更高、速度无优势，推荐 rk8v4 |
| `--kv-dtype sk4v4`（128K） | 1.61k | 83.8 | 7977 | 整段常驻，仅剩 215 MiB；256K 不可用 |
| `--kv-dtype sk4v4`（128K，cache 800） | 1.60k | 80.3 | 7813 | 同上，8 GB 不推荐 sealed |
| q8 n-gram 表 | 1.40k | 87.8 | 7787 | 显存不变（输出不同，接受率 100/108） |

### 16 GB 显卡推荐参数（128K）

新构建下 `--expert-cache-mib auto` 会随可用显存自动增大（128K 核心矩阵 cache 7562-9813 MiB），
整卡峰值 15147-15643 MiB（14.79-15.28 GiB），余量约 0.7-1.2 GiB。
显式 `--expert-cache-mib 8000` 时整卡峰值 15225-15415 MiB（14.87-15.05 GiB）；
GSQ rk8v4 off-stream 128K DFlash2 实测 165.9 vs auto 171.4 tok/s（-3%），接近 auto。

**速度优先：GSQ IQ3_S + DFlash2 4 + rk8v4（流式 KV）**

```bat
workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer" ^
  --host 127.0.0.1 --port 8080 --api-key sk123 --model-id ninfer-35b ^
  --max-context 131072 --prefill-chunk 1024 ^
  --expert-residency host --expert-cache-mib auto ^
  --host-kv-mib 2048 --kv-resident 4096 --kv-dtype rk8v4 ^
  --ngram-table "I:\model\q4km\q8-ngram.ninfer" ^
  --ngram-residency disk ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec dflash2 --draft-tokens 4
```

等价 KVMem 写法：去掉 `--kv-resident 4096`，改传
`--kvmem-budget 16384 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288`；未显式传
`--kv-resident` 时设备窗口默认为 B+R=18,432。若同时传 `--host-kv-mib 2048`，
`context cache | host images` 会显示 2.00 GiB。

**质量优先：UD-IQ4_XS + DFlash2 4 + sk4v4（sealed 整段常驻）**

```bat
workers\ninfer\ninfer-serve.exe ^
  "I:\model\gsq\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer" ^
  --host 127.0.0.1 --port 8080 --api-key sk123 --model-id ninfer-35b ^
  --max-context 131072 --prefill-chunk 1024 ^
  --expert-residency host --expert-cache-mib auto ^
  --kv-dtype sk4v4 ^
  --ngram-table "I:\model\q4km\q8-ngram.ninfer" ^
  --ngram-residency disk ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec dflash2 --draft-tokens 4
```

128K、128 output 实测（q8 表；整卡峰值含桌面/空闲基线约 0.4 GiB）：

| 模型 | KV / 模式 | cache MiB | prefill | decode | 接受率 | 整卡峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | rk8v4 off-stream (4096) | auto | 3.32k | 171.4 | 99/112 (88.4%) | 15443 |
| GSQ IQ3_S | rk8v4 off-stream (4096) | 8000 | 3.28k | 165.9 | 99/112 (88.4%) | 15337 |
| GSQ IQ3_S | rk8v4 kvmem 16K/2K | 8000 | 3.33k | 172.1 | 99/112 (88.4%) | 15225 |
| GSQ IQ3_S | sk4v4 sealed | 8000 | 4.26k | 197.9 | 100/108 (92.6%) | 15385 |
| UD-IQ4_XS | rk8v4 off-stream (4096) | auto | 3.28k | 119.8 | 100/108 (92.6%) | 15501 |
| UD-IQ4_XS | rk8v4 off-stream (4096) + `--gdn-state-fp16` | auto | 3.42k | 128.0 | 100/108 (92.6%) | 15501 |
| UD-IQ4_XS | sk4v4 sealed | 8000 | 4.35k | 139.7 | 100/108 (92.6%) | 15415 |

不同行因生成内容与接受率不同，decode 不能只按 KV 格式排序；更完整的 128K 矩阵（32 output）及
MTP 数据见下方「Qwen4-35B-A3B 支持」。

## Qwen4-35B-A3B 支持（2026-12-20 更新）

### 128K 固定测试（2026-12-20，build 100-gb80551b93）

RTX 5060 Ti 16 GB + 32 GB 系统内存。条件：124,103 token 固定 prompt
（`C:\temp\p124k.txt` + 40 次重复行指令），请求 `temperature 0`、`reasoning_effort none`、
`--max-context 131072 --prefill-chunk 1024 --expert-cache-mib auto`、
`--ngram-table I:\model\q4km\q8-ngram.ninfer --ngram-residency disk`。
默认请求 `max_tokens 32`（与旧表可比），另设 `max_tokens 128` 长输出对照。
`--expert-dma-share` 用默认 `auto`；MTP 显式 `--mtp-kv-dtype bf16`（另设默认 fp8 对照）。
DFlash2 为 4 drafts，MTP 为 3 drafts。表中 `decode [prefill]` 单位 tok/s；
整卡峰值为 `nvidia-smi` 采样（含桌面基线 390-442 MiB）。

模式：

- off-stream：`--kv-resident 4096 --host-kv-mib 2048`（最近 4096 位置留显存，历史在 pinned host）
- off-all：`--kv-resident all --host-kv-mib 2048`（整段 KV 常驻显存）
- kvmem 16K/2K：`--kvmem-budget 16384 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288`（不传 `--kv-resident`，设备窗口 B+R=18,432）
- sealed：只传 `--kv-dtype sk*`

#### rk8v4 / int8（32 output）

| 模型 | spec | KV | off-stream (4096) | off-all | kvmem 16K/2K | 接受率 | cache MiB s/all/kv | 整卡峰值 MiB s/all/kv |
|---|---|---|---:|---:|---:|---:|---|---|
| **GSQ IQ3_S** | DFlash2 4 | rk8v4 | **119.6 [3.32k]** | **144.7 [3.39k]** | **132.3 [3.33k]** | 24/28 (85.7%) | 8754 / 7859 / 8624 | 15427 / 15271 / 15285 |
| GSQ IQ3_S | DFlash2 4 | int8 | 125.2 [4.26k] | 133.1 [4.38k] | 114.2 [4.28k] | 23/28 (82.1%) | 8779 / 7562 / 8541 | 15421 / 15275 / 15331 |
| GSQ IQ3_S | MTP 3 | rk8v4 | 92.1 [3.08k] | 94.1 [3.14k] | 98.9 [3.09k] | 23/24 (95.8%) | 9320 / 8445 / 9132 | 15419 / 15399 / 15313 |
| GSQ IQ3_S | MTP 3 | int8 | 92.1 [4.00k] | 95.7 [4.10k] | 100.5 [4.00k] | 23/24 (95.8%) | 9244 / 8035 / 9098 | 15393 / 15293 / 15301 |
| UD-IQ4_XS | DFlash2 4 | rk8v4 | 77.4 [3.26k] | 74.9 [3.41k] | 74.8 [3.35k] | 23/32 (71.9%) | 9228 / 8172 / 9001 | 15643 / 15174 / 15309 |
| UD-IQ4_XS | DFlash2 4 | int8 | 83.9 [4.34k] | 91.4 [4.52k] | 86.1 [4.41k] | 24/28 (85.7%) | 9139 / 7827 / 8967 | 15445 / 15147 / 15372 |
| UD-IQ4_XS | MTP 3 | rk8v4 | 71.1 [3.17k] | 77.0 [3.22k] | 87.1 [3.17k] | 23/24 (95.8%) | 9813 / 8937 / 9647 | 15480 / 15467 / 15383 |
| UD-IQ4_XS | MTP 3 | int8 | 76.0 [4.11k] | 85.4 [4.24k] | 71.7 [4.12k] | 23/24 (95.8%) | 9789 / 8653 / 9545 | 15529 / 15439 / 15367 |

#### sealed（32 output）

| KV | 模型 | spec | prefill | decode | 接受率 | cache MiB | 整卡峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| sk4v4 | GSQ IQ3_S | DFlash2 4 | 4251.7 | 142.1 | 24/28 (85.7%) | 8155 | 15275 |
| sk4v2 | GSQ IQ3_S | DFlash2 4 | 4290.6 | 74.5 | 17/52 (32.7%) | 8430 | 15429 |
| sk2v2 | GSQ IQ3_S | DFlash2 4 | 4314.5 | 86.5 | 19/48 (39.6%) | 8559 | 15411 |
| sk4v4 | GSQ IQ3_S | MTP 3 | 3979.4 | 87.0 | 23/24 (95.8%) | 8803 | 15459 |
| sk4v2 | GSQ IQ3_S | MTP 3 | 4005.0 | 55.7 | 19/36 (52.8%) | 8987 | 15443 |
| sk2v2 | GSQ IQ3_S | MTP 3 | 4027.1 | 54.5 | 19/33 (57.6%) | 9119 | 15439 |
| sk4v4 | UD-IQ4_XS | DFlash2 4 | 4387.6 | 86.3 | 24/28 (85.7%) | 8711 | 15522 |
| sk4v2 | UD-IQ4_XS | DFlash2 4 | 4425.2 | 93.9 | 24/28 (85.7%) | 8856 | 15522 |
| sk2v2 | UD-IQ4_XS | DFlash2 4 | 4458.4 | 102.8 | 24/28 (85.7%) | 9001 | 15442 |
| sk4v4 | UD-IQ4_XS | MTP 3 | 4108.8 | 81.2 | 23/24 (95.8%) | 9287 | 15427 |
| sk4v2 | UD-IQ4_XS | MTP 3 | 4135.5 | 84.4 | 23/24 (95.8%) | 9502 | 15513 |
| sk2v2 | UD-IQ4_XS | MTP 3 | 4164.3 | 72.0 | 23/24 (95.8%) | 9649 | 15517 |

sealed 必须整段 KV 常驻显存；向 sealed 传入 `--kvmem`、`--kv-resident` 会被接受但不改变
sealed 的整段常驻行为（不报错），不会开启流式 KV 或 KVMem。`--host-kv-mib` 仍生效，
只影响 `context cache | host images`（8.00→2.00 GiB）。

#### 128 output 长输出对照（rk8v4，q8 表）

| 模型 | spec | 模式 | prefill | decode | 接受率 | 整卡峰值 MiB |
|---|---|---|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | off-stream (4096) | 3319.6 | 171.4 | 99/112 (88.4%) | 15443 |
| GSQ IQ3_S | MTP 3 | off-stream (4096) | 3080.2 | 147.5 | 95/96 (99.0%) | 15435 |
| UD-IQ4_XS | DFlash2 4 | off-stream (4096) | 3280.7 | 119.8 | 100/108 (92.6%) | 15501 |
| UD-IQ4_XS | MTP 3 | off-stream (4096) | 3167.2 | 111.2 | 95/96 (99.0%) | 15499 |
| GSQ IQ3_S | DFlash2 4 | off-stream (4096) + `--gdn-state-fp16` | 3335.2 | 178.7 (+4.3%) | 99/112 (88.4%) | 15443 |
| GSQ IQ3_S | MTP 3 | off-stream (4096) + `--gdn-state-fp16` | 3090.4 | 148.2 (+0.5%) | 95/96 (99.0%) | 15435 |
| UD-IQ4_XS | DFlash2 4 | off-stream (4096) + `--gdn-state-fp16` | 3424.6 | 128.0 (+6.8%) | 100/108 (92.6%) | 15501 |
| UD-IQ4_XS | MTP 3 | off-stream (4096) + `--gdn-state-fp16` | 3170.8 | 106.0 (-4.7%) | 95/96 (99.0%) | 15499 |

说明：

- `--gdn-state-fp16` 在 32 output 单次看似 -8%~+14%（GSQ DFlash2 +11.3%、GSQ MTP -7.9%、
  IQ4 DFlash2 +13.6%、IQ4 MTP +11.5%），128 output 重测仅 -4.7%~+6.8%，无稳定收益；
  默认关闭，按需开启。
- `--expert-dma-share 0`（缺失专家全部交 CPU 计算）在 32 output 明显变慢：
  GSQ DFlash2 119.6→63.0（-47.3%）、GSQ MTP 92.1→60.0（-34.9%）、
  IQ4 DFlash2 77.4→55.7（-28.0%）、IQ4 MTP 71.1→64.6（-9.2%）；
  即使叠加 `--gdn-state-fp16` 也仍比默认慢（GSQ DFlash2 69.3、GSQ MTP 59.3、
  IQ4 DFlash2 62.0、IQ4 MTP 68.0）。使用默认 `--expert-dma-share auto`。
- 32 output 太短，decode 对生成内容与接受率极敏感，跨输出长度不可直接比较：
  GSQ DFlash2 off-stream rk8v4 为 119.6（32 out）→171.4（128 out），
  IQ4 DFlash2 为 77.4（32 out）→119.8（128 out）。相对比较优先看 128 out 对照。
- 重复测量（同配置 128 out）：IQ4 MTP 111.2 / 107.1；GSQ MTP 147.5 / 146.0。

#### MTP 3：draft KV bf16 与默认 fp8（rk8v4，q8 表）

`--mtp-kv-dtype` 默认 `Fp8E4M3Row256`；比较显式 `--mtp-kv-dtype bf16` 与不传（默认 fp8）。

128 output：

| 模型 | 模式 | prefill bf16 → fp8 | decode bf16 → fp8 | 接受率 | device KV bf16 → fp8 | 整卡峰值 MiB bf16 / fp8 |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | off-stream (4096) | 3075-3080 → 3058.1 | 146.0-147.5 → 143.3 | 95/96 (99.0%) | 320 → 193 | 15435 / 15455 |
| GSQ IQ3_S | kvmem 16K/2K | 3090.7 → 3054.6 | 142.7 → 145.0 | 95/96 (99.0%) | 399 → 272 | 15329 / 15395 |
| UD-IQ4_XS | off-stream (4096) | 3153.9-3167.2 → 3133.6 | 107.1-111.2 → 109.0 | 95/96 (99.0%) | 320 → 193 | 15499 / 15455 |
| UD-IQ4_XS | kvmem 16K/2K | 3172.8 → 3131.7 | 116.8 → 116.7 | 95/96 (99.0%) | 399 → 272 | 15399 / 15355 |

32 output（单次，波动大）：

| 模型 | 模式 | decode bf16 → fp8 | 接受率 |
|---|---|---:|---:|
| GSQ IQ3_S | off-stream (4096) | 92.1 → 93.9 | 23/24 (95.8%) |
| GSQ IQ3_S | kvmem 16K/2K | 98.9 → 86.2 | 23/24 (95.8%) |
| UD-IQ4_XS | off-stream (4096) | 71.1 → 81.3 | 23/24 (95.8%) |
| UD-IQ4_XS | kvmem 16K/2K | 87.1 → 84.8 | 23/24 (95.8%) |

128 output 下两种 draft KV 差异在 ±3% 内，性能基本持平；默认 fp8 的 device KV 少约 127 MiB
（host pinned KV 不变，1020 MiB）。无需强制 `--mtp-kv-dtype bf16`；保留 bf16 只为与旧表可比。
DFlash2 草稿 KV 由 `--draft-kv-dtype` 控制，默认 `Int8Group64`。

#### 机制与参数说明（新构建实测）

- Qwen4-35B 上 KVMem 当前的实际作用：启用后若未显式传 `--kv-resident`，令设备 KV 窗口为
  `--kvmem-budget` + `--kvmem-gen-reserve`；`gen_reserve` 同时限制 prefill chunk 上限
  （按 128 对齐）；自动专家缓存增长余量由 384 MiB 变为 512 MiB。`--kvmem` 等价于默认
  `--kvmem-budget 32768 --kvmem-gen-reserve 1024 --kvmem-host-mib 16384`。
- 当前 Qwen4-35B 实现没有独立的 KVMem host 归档程序：流式 KV 始终按 `max_context` 为每层分配全量
  pinned host 缓冲（128K 时 rk8v4 1020 MiB、int8 1320 MiB），设备内只保留窗口块
  （kvmem 16K/2K：rk8v4 143 MiB、int8 186 MiB；off-stream 4096：80/103 MiB）。
  MTP 的 draft KV 使设备块增加：rk8v4 off-stream 80→320 MiB、kvmem 143→399 MiB；
  int8 off-stream 103→339 MiB、kvmem 186→442 MiB。
- `--kvmem-host-mib` 在 Qwen4-35B 上不生效/未使用；`context cache | host images` 由
  `--host-kv-mib` 控制（默认 8.00 GiB，传 2048 则 2.00 GiB）。kvmem 模式未传该开关时显示 8.00 GiB。
- sealed（sk*）强制整段 KV 常驻设备；`--kvmem`、`--kv-resident` 被接受但不生效（不报错），
  `--host-kv-mib` 仍生效（只影响 `context cache | host images`，8.00→2.00 GiB）。
- rk8v4 / int8 支持流式：`--kv-resident 4096` 只留最近 4096 位置块，`all` 整段常驻。
- `--expert-cache-mib auto` 会随可用显存自动增大（本次核心矩阵 cache 7562-9813 MiB），
  整卡峰值 15147-15643 MiB（14.79-15.28 GiB）；需要留固定余量时显式设置缓存大小。
- `--expert-dma-share` 默认 `auto`；`--gdn-state-fp16` 默认关闭。

**HTML 生成：不限输出（2026-12-18，旧构建，WebUI 接口）**

GSQ-RCO IQ3_S，`--kv-dtype sk4v4 --kv-resident all --prefill-chunk 1024 --expert-cache-mib auto`，
q8 表，`--max-context 262144`；请求不传 `max_tokens`、不传 `ignore_eos`、不传 `reasoning_effort`
（服务端默认 xhigh），等模型自行停止。`output` 为完成 token 数（含思考），`accept` 为草稿接受比例。
该表为旧构建历史数据，本次未重测。

| KV | spec | output | decode | accept | 耗时 | HTML |
|---|---|---:|---:|---:|---:|---:|
| sk4v4 | DFlash2 4 | 30,794 | 86.0 | 19,589/44,824 (43.7%) | 359.1 s | 17.3 KB |
| sk4v4 | MTP 3 | 26,578 | 80.8 | 17,172/28,221 (60.8%) | 329.3 s | 15.0 KB |
| rk8v4 | DFlash2 4 | 24,166 | 85.3 | 15,253/35,652 (42.8%) | 284.0 s | 15.1 KB |
| rk8v4 | MTP 3 | 53,518 | **91.1** | 34,881/55,914 (62.4%) | 588.4 s | 17.4 KB |
| int8 | DFlash2 4 | 26,749 | **92.5** | 16,727/40,088 (41.7%) | 289.6 s | 18.7 KB |
| int8 | MTP 3 | 36,590 | 90.7 | 23,587/39,012 (60.5%) | 403.9 s | 15.5 KB |

六次都以 `finish_reason: stop` 自行结束（xhigh 思考约 4.7-11 万字符后才写 HTML）。decode 在 80.8-92.5 tok/s：DFlash2 的接受率约 42-44%，MTP 约 61-63%，不同 KV 格式之间的差别小于输出长度的差别。

质量对比（PPL/KL）与 WebUI HTML 对比尚未在最新 sealed 参数下重测；sealed 的数值正确性
目前由 `ninfer_kv_sealed_test`（FP64 oracle）保证。

### 27B（历史配置）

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
