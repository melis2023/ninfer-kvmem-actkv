# KVMem + ActKV · ninfer 后端

基于 [kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) 与 **ActKV**
（[arXiv:2609.31395](https://arxiv.org/pdf/2609.31395)，中国科学技术大学提出）：

- **KVMem**：把长上下文稀疏成固定窗口（`budget` 历史块 B + `gen_reserve` 工作区 R），
  Host/磁盘归档其余 KV，用固定大小的注意力窗口换取 200K/262K 可用上下文。
- **ActKV**：面向行动的检索保持策略（LRFU 历史排序等），提升长会话关键块召回。

QQ 交流群：**1040777853**。本项目仅供研究学习，稳定使用请前往 kvmem 原作者。

近期ninfer更新比较频繁，可自行尝试编译，目前在qwen4 35b下，gsqiq3xs，在deepseek harness中，能够实现100+的decode，2000+的prefill，与其他引擎扔有差异。
后续会逐步同步ninfer上游，本项目扔作为研究使用。

#最新更新加入Muse-Glimmer-1.5-30B的支持，暂时需要自己编译


## 最近更新（2026-12-27）

- **Muse 全量 KV 驻留（`--muse-kv-resident off|host|auto`），支持 1,048,576（1M）上下文，替代 KVMem 的 dense 注意力路径**：
  - `off`：全部 KV 留在显存（放得下时）；`host`（即 `--kv-host-vmm`）：13 个全注意力层（每 4 层一个）的 KV 全部放在 pinned Host VMM，39 个滑动窗口层留在显存；`auto`：优先把全注意力层 KV 留在显存，放不下时只把放不下的层溢出到 Host VMM，全部放得下时等同 `off`（不启用 KVMem）。
  - Host VMM 层的 decode 按层异步 DMA staging + CUDA Graph：显存宽裕时 2 个 staging slot（双 stream 流水），只够 1 个 slot 时自动降为 1 个，0 个 slot 时 decode 直接读取 Host 映射的量化 KV；prompt 路径按实际显存自动选择 mask / F16 staging 容量（启动日志 `prompt cap`），不再随上下文线性分配约 2 GiB 的固定 prompt 缓冲；超出该容量的长 prompt 分块走 `decode_attention` 直接对量化 KV plane 做注意力（KV 仍正常写入，结果正确，速度约 0.4k tok/s）。
  - 配合 `--no-kvmem --kv-dtype int8`，16G 卡（RTX 5060 Ti 16GB，Coder393 Q3-XXS + DFlash2 4 drafts + lookup 4 + vision 放 host 内存）实测：200K `auto` LongMemEval 19/20（两次 633.6s / 1157.8s，端到端耗时差异来自 200K 前缀缓存命中次数，单题 prefill/decode 速度持平）；**512K 与 1,048,576 上下文**在 `auto` 和 `host` 下均可正常加载并完成对话（1M 自动选择单 decode staging slot + 约 100K~250K prompt cap，启动后仍剩约 0.2~0.4 GiB 显存）；1M 下 8K 短 prompt 快路径 prefill ~1.15k tok/s、DFlash2 decode ~88 tok/s；decode 输出与全显存 KV、`--spec none` greedy 结果一致。

## 最近更新（2026-12-26）

- **2.1 版本（`ninfer-actkv-2.1`）· Muse KVMem 长上下文质量修复**：
  - 窗口化 prefill 分块携带 `--kvmem-keep` 结构页（最多一半 carry 上限）与最近 probe
    热点页（默认最多 96 页 / 6,144 token），并以半窗口（默认 16,384 token）周期 probe
    刷新选页，避免长 prompt 中间 chunk 只看到局部窗口而写入失真的 KV
    （`GLIMMER_PREFILL_CARRY_PAGES` / `GLIMMER_PREFILL_PROBE_INTERVAL` 可调）。
  - decode 窗口滑动时（约每 `--kvmem-gen-reserve` 个生成 token）用最近 64 个生成
    token 的 full-attention Q 对 prompt + 生成页重新做 Mean-K 选页，更新 active/sticky
    页；DFlash2/verify 的 Q 在 commit 时入 ring，仅接受 token 参与
    （`GLIMMER_DECODE_REFRESH=0` 可关闭，`GLIMMER_DECODE_PROBE_ROWS` 可调）。
  - 修复 `--kvmem-query-scorer meanq-cosine` 选页时 query sums 为空导致的 HTTP 500。
  - 实测（256K 配置，temp 0，DFlash2 4 drafts + lookup 4，150K token 文档，40 行长输出
    后回答 3 条深处事实）：当前版 3/3 全对、3m53s、推理 3,140 token；2.0 基线 1/3、
    5m54s、推理 9,486 token。3 次 decode 重检索后最终答案仍全对且逐字一致。
- **Muse KVMem 2.0 优化**：窗口化流式 prefill（`--kvmem-prefill-window`，默认 32768，
  保留 preamble 页；0 恢复全前缀精确 prefill）、KVMem flash-attention decode 与
  paired F16 verify、DFlash2 草稿短词表（65,807 基础 token + 1,024 动态上下文行；
  完整 selector codebook 仍 mapped host，短词表行进显存，自动启用）。
- 推荐启动命令与实测见下方 Muse 章节；`launch_35b.pyw` Muse 页面默认值、
  `launch_muse.profile.json`、`muse-200-393.bat`、`muse-200-gsq.bat` 已同步。


# Muse-Glimmer-1.5-30B（16G-1M Host KV 推荐配置）

```bat
dist\ninfer-cuda13-win64-sm75-120a\infer-serve.exe ^
  I:\model\ISTA-DASLab\Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF\Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3-XXS.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id muse-glimmer --lookup-ngram 4 ^
  --muse-kv-resident auto --no-kvmem ^
  --max-context 1048576 ^
  --prefill-chunk 256 ^
  --kv-dtype int8 ^
  --vision --embedding-residency host --device-state-slots 0 ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 ^
  --temperature 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
```

- `--muse-kv-resident host` 强制全注意力层走 Host VMM；`auto` 会在显存宽裕时保留更多或全部全注意力层在显存。1M 下 `auto` 在 16G 卡上自动选择 1 个 decode staging slot 与约 100K~250K 的 prompt cap（随可用显存浮动）；prompt 超过 cap 的分块会走标量 `decode_attention`（约 0.4k tok/s，结果仍正确），1M 满载长 prompt 想保持 ~1k tok/s prefill 需要更大显存或关闭 DFlash2/vision 提高 cap。`muse-start.bat` 默认即为此 1M 配置。

# Muse-Glimmer-1.5-30B（16G-512K KVMem 推荐配置）

```bat
dist\ninfer-cuda13-win64-sm75-120a\infer-serve.exe ^
  I:\model\ISTA-DASLab\Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF\Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q3-XXS.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id muse-glimmer ^
  --max-context 512000 ^
  --prefill-chunk 256 ^
  --kv-dtype int8 ^
  --kvmem-budget 36834 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 --kvmem-keep ^
  --vision --embedding-residency host --device-state-slots 0 ^
  --lookup-ngram 4 ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 ^
  --temperature 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
```

- GSQ-RCO IQ3_XXS 模型：把路径换成 `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.ninfer` 即可。
- `launch_35b.pyw` Muse 页面默认值、`launch_muse.profile.json`、`muse-200-393.bat`、
  `muse-200-gsq.bat` 已同步这套参数。
- Muse 默认启动参数为 DFlash2 `--draft-tokens 4` + `--lookup-ngram 4`（与 `muse-start.bat`、`launch_muse.profile.json` 一致）；上下文 lookup 命中时优先于 DFlash2 草稿。
- DFlash2 草稿短词表自动启用：65,807 基础 token + 1,024 上下文行；完整两张 selector
  codebook 仍在 mapped host（197.3 MiB），短词表 codebook 行 64.3 MiB + 行映射约
  1.5 MiB 在显存。64K 稳态 512-token decode 由 54.5 提升到 **56.0 tok/s（+2.7%）**，
  接受率持平（44.4% → 44.6%）。
- `--kvmem-prefill-window` 默认 32768（窗口化流式 prefill），设 0 恢复全前缀精确 prefill。
- 详细说明见 `dist/ninfer-cuda13-win64-sm75-120a/MUSE-OPTIMIZATION.md`。

### Muse 实测（2026-12-26，RTX 5060 Ti 16GB，Coder393 Q3-XXS，greedy）

| 测试 | 结果 |
|---|---|
| 64K 稳态 512-token decode（ignore_eos） | 基线 54.5 → **56.0 tok/s**；接受 304/684（44.4%）→ 304/681（44.6%） |
| 64K 召回（needle@8K，`XRAY-7391-QUARTZ`） | prompt 64,638，prefill 63.4s / 1019.3 tok/s，recall ✅ |
| 512K 召回（needle@360K，`XRAY-7391-QUARTZ`） | prompt 503,657，wall 504.8s，prefill 504.2s / **998.9 tok/s**，13-token decode 42.4 tok/s，recall ✅ |
| 512K 启动（vision on） | 18.5s，free **262.7 MiB** |
| 256K 启动（vision on） | free **292.3 MiB**（仅多 30 MiB；runtime 1.48 GiB 与 workspace 631 MiB 不变，省的是 Host KV 3353→1677 MiB） |
| 短请求 2+2=4 | 9 token，accepted 6/6，86 tok/s |

注意：

- `--max-context` 降到 256K 不会缩小 KVMem 设备窗口（由 `--kvmem-budget 36834 +
  --kvmem-gen-reserve 2048 = 38,848` token 决定）或 workspace；要省显存需调
  budget/reserve、`--prefill-chunk`、`--vision` 或关闭 DFlash2 短词表（省 65.8 MiB）。
- 当前 artifact 的 DFlash2 来自 `dflash-...-Q3_K.gguf`（总权重 1.366 GiB）；
  换 `dflash-...-Q4_K_M.gguf` 会多约 **385 MiB** 显存，当前 512K free 263 MiB 装不下。
- ninfer 不支持 EXL3 权重格式；EXL3 3.5bpw（如 Honkware 的 Muse EXL3）不能直接转换，
  需先用 ExLlamaV3 反量化为 BF16 再用 ninfer 配方重新量化，或保留 BF16（约 60 GB）。


模型地址：

https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF

https://modelscope.cn/models/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF

https://modelscope.cn/models/Merkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink

# QWEN4 35B-8G RAM

### 64K llm_speedtest 测速（2026-12-21）

条件：`llm_speedtest` Python 后端（`I:\llama\llm_speedtest-main\python`），64K prompt（65,573 token）、
`max_tokens 128`、并发 1；MTP 3 drafts；q4 n-gram 表；rk8v4；KVMem 36834/2048；
`--embedding-residency host --device-state-slots 0` 腾出显存，专家缓存 1400 MiB。
速度取自服务日志的 `req#N done` 统计（prefill / decode），显存为 `nvidia-smi` 整卡 used 峰值
（含桌面基线）。

启动参数（两个模型相同，仅模型文件不同；即 `kvmem-8g.bat` 的配方）：

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 256 ^
  --expert-residency host --expert-cache-mib 1400 ^
  --embedding-residency host --device-state-slots 0 ^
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
| GSQ IQ3_S | ninfer-35b | 65,573 | 1,450 | 50.4 | 60.6% | 7,506 |
| UD-IQ4_XS | ninfer-35b | 65,573 | 1,730 | 36.2 / 39.8（两次） | 55.7% / 57.1% | 7,840 |

GSQ IQ3_S 在 1200 MiB 缓存下：temp 0.9 为 45.2 tok/s（峰值 7,360 MiB），temp 0 为 54.1 tok/s（峰值 7,370 MiB）。

8G 卡若显存吃紧（OOM），把 `--expert-cache-mib` 降到 1200 / 1000 即可；同一份配方封装在
`dist` 两个版本目录和 `workers\ninfer` 下的 `kvmem-8g.bat`（默认 GSQ IQ3_S + 1400 MiB）。
如需调整显存峰值占用，可修改budget大小，以及expert-cache-mib专家数量。

# QWEN4 35B-16G RAM

### 64K llm_speedtest 对比（2026-12-21）

条件：`llm_speedtest` Python 后端（`I:\llama\llm_speedtest-main\python`），64K prompt（65,573 token）、
`max_tokens 128`、并发 1；q4 n-gram 表；rk8v4；off-stream（`--kv-resident 4096`，未启用 KVMem）；
DFlash2 草稿 KV 为 `--draft-kv-dtype bf16`。
速度取自服务日志的 `req#N done` 统计（prefill / decode），显存为 `nvidia-smi` 整卡 used 峰值
（含桌面基线）。每个模型、每种 spec 单次运行，采样随机性会带来约 10% 波动。

启动参数（DFlash2 为 `--spec dflash2 --draft-tokens 4`；MTP 对照换成
`--spec mtp --draft-tokens 3`，其余相同；即 `kvmem-16g.bat` 的配方）：

```bat
I:\llama\kvmem-llama.cpp-multi-backend-framework\dist\ninfer-cuda13-win64-sm75-120a\ninfer-serve.exe <model.ninfer> ^
  --host 127.0.0.1 --port 8080 --model-id ninfer-35b ^
  --max-context 256000 --prefill-chunk 256 ^
  --expert-residency host --expert-cache-mib auto ^
  --kv-dtype rk8v4 ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --kv-resident 4096 --host-kv-mib 8192 ^
  --ngram-table I:\model\q4km\q4-ngram.ninfer --ngram-residency disk ^
  --spec dflash2 --draft-tokens 4 --draft-kv-dtype bf16 ^
  --vision --vision-residency overlay --vision-max-merged 16384
```

模型文件：

- GSQ：`I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer`
- UD-IQ4_XS：`I:\model\gsq\Qwen4-35B-A3B-UD-IQ4_XS-builtin.ninfer`

| 模型 | spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 | 整卡显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 65,573 | 1,780 | 114.0 | 48.9% | 15,681 |
| GSQ IQ3_S | MTP 3 | 65,573 | 1,660 | 100.0 | 57.7% | 15,638 |
| UD-IQ4_XS | DFlash2 4 | 65,573 | 2,600 | 91.0 | 50.7% | 15,718 |

该配置 `--expert-cache-mib auto` + `--host-kv-mib 8192`，整卡显存接近 16 GB 上限。
`kvmem-16g.bat` 默认 GSQ IQ3_S + DFlash2 4 drafts，`kvmem-16g.bat <model.ninfer> mtp` 切 MTP 3。

### 64K sk4v4 对比（2026-12-21）

条件：同上，KV 换成 `--kv-dtype sk4v4 --kv-resident all`（sealed KV 整段驻留设备）。

| 模型 | spec | prompt tokens | prefill tok/s | decode tok/s | 接受率 | 整卡显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 65,536 | 1,810 | 110.4 | 26.5% | 15,416 |
| GSQ IQ3_S | MTP 3 | 65,536 | 1,664 | 124.7 | 54.8% | 15,800 |
| UD-IQ4_XS | DFlash2 4 | 65,536 | 2,569 | 100.3 | 40.3% | 15,588 |
| UD-IQ4_XS | MTP 3 | 65,536 | 2,629 | 86.2 | 39.0% | 15,581 |

# 网页生成（WebUI）

### 鹈鹕骑车 HTML（2026-12-21）

条件：WebUI 同款 OpenAI 请求，prompt「制作一个鹈鹕骑车html文件」，`max_tokens 16384`；
DFlash2 4 drafts、bf16 草稿 KV，MTP 3 drafts；16G 参数（rk8v4 off-stream
`--kv-resident 4096 --host-kv-mib 8192`），T=0.9。prompt 均为 31 token，模型都在上限内自行结束。

| 模型 | spec | output tokens | prefill tok/s | decode tok/s | TTFT | 总耗时 | 接受率 |
|---|---|---:|---:|---:|---:|---:|---:|
| GSQ IQ3_S | DFlash2 4 | 4,432 | 87.2 | 194.4 | 357 ms | 23.1 s | 70.9% |
| GSQ IQ3_S | MTP 3 | 3,540 | 134.0 | 167.5 | 233 ms | 21.4 s | 81.3% |
| UD-IQ4_XS | DFlash2 4 | 8,606 | 49.0 | 116.8 | 634 ms | 74.3 s | 50.0% |
| UD-IQ4_XS | MTP 3 | 3,775 | 102.9 | 131.6 | 303 ms | 29.0 s | 73.9% |

短 prompt 的 prefill 数值由固定开销主导，不代表长 prompt 的 prefill 能力。
UD-IQ4_XS 的 DFlash2 这次生成了 8,606 token（含大段 reasoning），耗时也最长。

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
