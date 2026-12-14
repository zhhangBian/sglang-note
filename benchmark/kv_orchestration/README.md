# KV Cache Orchestration 实验指南（8×H100 · DeepSeek-V4-Flash FP4）

本目录提供可复现的端到端对比测试脚本，用于在单台 8×H100（80GB）节点上基于全量 **AgentX** 多轮会话数据集，对比 **Baseline** 与 **Orchestrated（KV 缓存编排）** 的延迟、吞吐与三级缓存（GPU HBM / Mooncake DRAM / NVMe SSD）读写表现。

- **整合分支**：`https://github.com/zhhangBian/sglang-note`（分支 `feat/kv-orchestration-all-in-one`）
- **包含内容**：Engine 控制面（PR `#57065`）+ Engine Linker 执行层（PR `#54180`）+ Router KV 编排器（PR `#54181`）+ 本评测脚本
- **对比口径**：
  - `baseline` 与 `orchestrated` 使用完全相同的模型权重、GPU 分配、Session Radix Cache、Mooncake Direct Linker（含 SSD offload）和 `cache_aware` 路由策略，各自启动独立的 Mooncake Master、metadata server、SGLang Engine 实例和 `sgl-router`。
  - `orchestrated` 默认启用 Router 请求预取、Engine 队首预取和 GPU PIN（租期 2 秒，锁定比例上限 25%）。预取向 Mooncake 提交 SSD 到 DRAM 的提升提示，实际完成量以 Master 计数器为准。

---

## 1. 硬件与软件环境准备

### 1.1 节点资源要求（单机 8×H100 80GB）

| 项目 | 建议配置 | 说明 |
|---|---|---|
| GPU | 8× NVIDIA H100 80GB（单节点） | `2×TP4` 和 `1×TP8` 均占满 8 张卡 |
| 主机内存（DRAM） | ≥ 384 GB 空闲 | 默认 8 个 rank × 12 GiB Mooncake DRAM（96 GiB）+ 8 × 16 GiB offload 缓冲区（128 GiB）+ 系统/进程内存 |
| 本地 NVMe SSD | `SSD_DIR` 所在盘 ≥ 600 GB 空闲 | 每个写入 rank 上限 256 GiB；每次测试结束后脚本会自动清理 SSD 临时文件 |
| 网络 | RDMA 网卡（默认 `mlx5_0`） | 无 RDMA 时可传 `--mooncake-protocol tcp` 回退 TCP |
| 本地端口 | `28740–28745` 和 `28900–28903` 空闲 | Metadata、Master、Router 和两个 Engine 使用第一组端口。每个 Engine 使用一对独立的 KV 事件发布与回放端口。 |

### 1.2 拉取代码与构建组件

```bash
# 1. 拉取整合分支
git clone -b feat/kv-orchestration-all-in-one \
  https://github.com/zhhangBian/sglang-note.git /src/sglang
cd /src/sglang

# 2. 编译带 KV 编排器的 sgl-router（脚本会自动识别 sgl-router/target/release/sgl-router）
(cd sgl-router && cargo build --release --bin sgl-router)

# 3. 确认 Engine Python 环境已安装 SGLang 依赖及 Mooncake >= 0.3.14
#    （需包含支持 SSD offload 的 mooncake_master 及支持 ExistOptions.prefetch_to_memory 的 mooncake python 包）
/opt/sglang-venv/bin/python -c "import mooncake.store as ms; o = ms.ExistOptions(); o.prefetch_to_memory = True; print('Mooncake OK')"
which mooncake_master

# 4. 安装 AgentX 客户端（AIPerf，建议使用独立 Python 3.12 venv）
#    仓库：https://github.com/SemiAnalysisAI/agentx-harness
#    安装后确认 aiperf 可执行文件位置，例如 /opt/agentx-venv/bin/aiperf
/opt/agentx-venv/bin/aiperf --version
```

脚本只修改运行目录里的 AIPerf 副本。AgentX harness 需要支持数据集就绪通知或重试。脚本保留每轮原始输出预算。WEKA 对零输出轮次发送 1 个 token 的预算，日志会同时记录这两个值。

---

## 2. 下载模型与全量 AgentX 数据集

### 2.1 下载模型：DeepSeek-V4-Flash（FP4）

两套重点实验统一使用 **DeepSeek-V4-Flash（284B）FP4** 官方权重（权重体积约 160 GB）：

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4-Flash \
  --local-dir /models/DeepSeek-V4-Flash
```

确认 `/models/DeepSeek-V4-Flash/tokenizer.json` 存在（Router 分词必需）。如果使用 `deepseek-ai/DeepSeek-V4-Flash-0731`，直接将 `MODEL_PATH` 指向该目录即可。

**DeepSeek-V4-Flash 在 H100 上运行的关键参数（已写入预设脚本）：**
- `--page-size 256`：DeepSeek-V4 的 C128 压缩 KV 池强制要求 page size 为 256（不可改为 64）。
- **不要指定 `--attention-backend fa3`**：留空由 SGLang 自动选择 `dsv4`。
- `--extra-engine-args "--moe-runner-backend marlin"`：SGLang 官方 H100（SM90）FP4 权重推荐的 MoE 后端。
- **不要开启 `--enable-hisparse`**：当前 Direct External Linker 不支持 HiSparse 池。
- **不要开启投机解码（EAGLE / DSPARK）**：保证 KV 缓存命中与延迟对比纯净可控。

### 2.2 下载并解包全量 AgentX 数据集

官方全量 AgentX 会话数据由 SemiAnalysis 发布在 Hugging Face：

- **推荐默认（256K 截断版，直接对应 `--context-length 262144`）**：
  - 数据集：[`semianalysisai/cc-traces-weka-062126-256k`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k)
  - 规模：**393 条完整会话树**、28,444 轮主对话、1,697 个子代理组、68,266 次请求（`traces.jsonl` 约 569 MB），所有单次请求严格满足 `input + output <= 256,000` tokens，在 256K 上下文下不会发生截断或上下文溢出。
- **原始 1M 全量版（可选）**：
  - 数据集：[`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)（`traces.jsonl` 约 1.85 GB）。若下载此版本并在 256K 上下文下运行，解包时加上 `--max-context-length 262144` 即可按整棵树过滤（不修改任何条目内容）。

Hugging Face 下载得到的是按行组织的 `traces.jsonl`，而 AIPerf 的 `--custom-dataset-type weka_trace` 需要每条会话一个 `.json` 文件（`weka/*.json`）。使用内置的 `prepare-dataset` 命令**逐字节无损解包**并生成校验清单：

```bash
# 1. 下载全量 AgentX 256K 数据集
huggingface-cli download semianalysisai/cc-traces-weka-062126-256k \
  --repo-type dataset \
  --local-dir /data/agentx/cc-traces-weka-062126-256k

# 2. 逐字节解包为 weka/*.json + manifest.json（不改动任何会话内容）
python3 benchmark/kv_orchestration/run_bench.py prepare-dataset \
  --source /data/agentx/cc-traces-weka-062126-256k \
  --output /data/agentx/agentx-full-256k
```

> 备选：如果环境中只有精简的 61 棵会话树数据池（`development-qualified`，128K 上限），也可直接运行，但请在命令末尾覆盖 `--context-length 131072 --concurrency 61 --dram-gib-per-rank 8`。

---

## 3. 实验矩阵与配置设计（8×H100 80GB）

重点运行以下 **2 组**实验（均在全量 393 会话数据集上测试，**总时长 20 分钟** = 前 3 分钟预热 + 后 17 分钟稳态统计窗口）：

| 优先级 | 实验名称 | 预设脚本 | 拓扑与共享关系 | 并发 (`C`) | 时长 / 预热 | `--mem-fraction-static` | Mooncake DRAM（每 rank / 节点总计） | SSD 配额（每 rank） | 预期压力特征 |
|---|---|---|---|---:|---|---:|---|---:|---|
| **1（主实验）** | **`2×TP4` 双实例共享 Master** | `presets/deepseek_v4_flash_2x4.sh` | 2 个 TP4 Engine 共享 1 个 Mooncake Master 与 1 个 Router | **128** | **20m / 3m**（17m 稳态） | `0.85` | `12 GiB` / **96 GiB**（~82 GiB 触发淘汰） | `256 GiB` | 每卡权重 ~40–45 GB，单实例 GPU L1 KV 仅 ~20–25 GB，高并发下持续触发 GPU 淘汰、DRAM 淘汰与跨实例 SSD 共享读取 |
| **2（主实验）** | **`1×TP8` 单实例大并发** | `presets/deepseek_v4_flash_1x8.sh` | 1 个 TP8 Engine + 1 个 Mooncake Master + 1 个 Router | **128** | **20m / 3m**（17m 稳态） | `0.80` | `12 GiB` / **96 GiB**（~82 GiB 触发淘汰） | `256 GiB` | 单卡权重 ~20–22 GB，适度收紧 GPU 静态显存比例以形成真实 L1→L2→L3 换入换出压力 |
| 不适用 | `4×TP2` | — | — | — | — | — | — | — | **80GB H100 显存不足**：DeepSeek-V4-Flash FP4 权重按 TP2 切分后单卡仅权重就约 80 GB，无空间容纳 KV 缓存与激活值，无法启动 |
| 参考 | `Qwen3-32B` `2×TP2` | `presets/qwen3_32b_2x2.sh` | 4×H100 2×TP2 共享 Master | 61 | 15m / 3m（12m 稳态） | `0.80` | `48 GiB` / 192 GiB | `160 GiB` | 4 卡小模型验证基准 |

### 为什么这么配置缓存大小与并发？

1. **DeepSeek-V4 的 KV 体积小且在 TP 内复用**：`DeepSeek-V4-Flash` 使用压缩稀疏注意力，每个 token 的 KV 体积明显小于常规 GQA 模型（约为 Qwen3-32B 的 1/5），且在 Direct Linker 中按 `rank_replicated=True` 仅由 TP rank 0 写出一份副本，不同 TP rank 与同 Master 下的多个实例共享同一份外部 KV。
2. **必须让工作集真实溢出到 SSD 才能测出编排收益**：在 `C=128` 并发、256K 上下文下，活跃会话的工作集约为 180–320 GiB。如果把 Mooncake DRAM 配得过大（如 384 GiB），整个工作集都会留在内存中，几乎不触发 SSD 读盘；配成 **96 GiB 节点总 DRAM（12 GiB/rank × 8 ranks）** 后，活跃会话会持续在 GPU HBM → Mooncake DRAM → NVMe SSD 之间周转，贴近真实长程 Agent 生产负载。
3. 预设的 20 分钟包括 3 分钟预热和 17 分钟计数器采样。长请求可能在采样结束后才完成。用 `--request-timeout-s` 统一配置客户端、Router 和回放收尾时限，默认 2400 秒。

---

## 4. 一键执行步骤

在仓库根目录 `/src/sglang` 执行以下命令（将路径与网卡地址替换为目标 H100 节点的实际值）：

### 4.1 设置环境变量

```bash
cd /src/sglang

export PYTHON_BIN=/opt/sglang-venv/bin/python
export AIPERF_BIN=/opt/agentx-venv/bin/aiperf
export MODEL_PATH=/models/DeepSeek-V4-Flash
export DATASET_DIR=/data/agentx/agentx-full-256k
export SSD_DIR=/mnt/nvme/kv-linker-ssd

# RDMA 网卡与对应本机 IP（通过 ip addr / ibv_devinfo 查看）
# 如果节点没有 RDMA，请改用：export MOONCAKE_PROTOCOL=tcp MOONCAKE_LOCAL_HOST=127.0.0.1 MOONCAKE_DEVICE=""
export MOONCAKE_LOCAL_HOST=<本机RDMA网卡IP>
export MOONCAKE_DEVICE=mlx5_0
```

> `SGLANG_DIR` 默认自动识别当前仓库根目录；`ROUTER_BIN` 默认自动识别 `sgl-router/target/release/sgl-router`；`MASTER_BIN` 默认查找 `mooncake_master`。如需显式指定，可额外 export `ROUTER_BIN`、`MASTER_BIN`、`OUTPUT_DIR`。

### 4.2 先做命令预览（Dry-Run，不启动服务）

```bash
benchmark/kv_orchestration/presets/deepseek_v4_flash_2x4.sh dry-run --gpus 0,1,2,3,4,5,6,7
benchmark/kv_orchestration/presets/deepseek_v4_flash_1x8.sh dry-run --gpus 0,1,2,3,4,5,6,7
```

检查输出的 JSON 中以下关键项是否正确：
- Engine 参数包含 `--page-size 256`、`--context-length 262144`、`--trust-remote-code`、`--moe-runner-backend marlin`、`--enable-session-radix-cache`、`--enable-unified-cache-external-linker`，且**不包含** `--attention-backend fa3`。
- `orchestrated` 组包含 `--kv-control-config`（Engine）和 `--kv-orchestration-config`（Router），`baseline` 组不包含这两项。
- AIPerf 参数包含 `--concurrency 128`、`--benchmark-duration 1200`、`--max-context-length 262144`。

### 4.3 运行实验 1：`2×TP4`（双实例共享 Master）

```bash
benchmark/kv_orchestration/presets/deepseek_v4_flash_2x4.sh run \
  --gpus 0,1,2,3,4,5,6,7 \
  --output-dir ./runs-dsv4-2x4
```

脚本依次运行 `baseline` 和 `orchestrated`，启动时打印本次运行目录。模型加载、AgentX 初始化和在途请求收尾会增加总耗时。

完成后生成对比表：

```bash
python3 benchmark/kv_orchestration/run_bench.py summarize ./runs-dsv4-2x4/<RUN_ID>
```

### 4.4 运行实验 2：`1×TP8`

```bash
benchmark/kv_orchestration/presets/deepseek_v4_flash_1x8.sh run \
  --gpus 0,1,2,3,4,5,6,7 \
  --output-dir ./runs-dsv4-1x8
```

完成后生成对比表：

```bash
python3 benchmark/kv_orchestration/run_bench.py summarize ./runs-dsv4-1x8/<RUN_ID>
```

### 4.5 续跑与单项消融（可选）

每次运行可用 `--actions` 为所有 `orchestrated*` 组选择一种配置。追加消融时，请使用新的组名和同一套压力参数。续跑会校验脚本、数据集、设备分配、完成标记和请求记录。请单独保留失败目录。

| `--actions` | Router 请求预取 | Engine 队首预取 | GPU PIN |
|---|---|---|---|
| `none` | 关 | 关 | 关 |
| `pin` | 关 | 关 | 开 |
| `prefetch` | 开 | 关 | 关 |
| `queue_prefetch` | 关 | 开 | 关 |
| `both_prefetch` | 开 | 开 | 关 |
| `pin_prefetch`（默认） | 开 | 开 | 开 |

`pin` 和 `pin_prefetch` 在本评测中默认允许排队请求接手 PIN。租约到期时，若同一 worker 的等待队列里已有相同缓存命名空间、相同前缀的请求，Engine 会保留引用，直到该请求离队或再过 30 秒。原租约按时失效，显式释放不会触发交接。Engine 独立运行时默认关闭交接。用 `--kv-control-cache-limits '{"pin_handoff_timeout_s":0}'` 可在评测中关闭它。

建议在 1×TP8 上依次比较 `baseline`、`none`、`pin` 和默认组合。`none` 保留编排服务，关闭会话动作和预取。若需区分两路预取的贡献，再比较 `prefetch`、`queue_prefetch` 和 `both_prefetch`。

```bash
# 先单跑 baseline 检查压力
benchmark/kv_orchestration/presets/deepseek_v4_flash_2x4.sh run \
  --gpus 0,1,2,3,4,5,6,7 \
  --arms baseline \
  --output-dir ./runs-dsv4-2x4

# 只跑了 baseline 也能查看压力指标
python3 benchmark/kv_orchestration/run_bench.py summarize ./runs-dsv4-2x4/<RUN_ID>

# 压力合适后，在同一个目录补跑 orchestrated
benchmark/kv_orchestration/presets/deepseek_v4_flash_2x4.sh run \
  --gpus 0,1,2,3,4,5,6,7 \
  --resume-run ./runs-dsv4-2x4/<RUN_ID> \
  --arms orchestrated

# 可选：追加仅 prefetch 对照组
benchmark/kv_orchestration/presets/deepseek_v4_flash_2x4.sh run \
  --gpus 0,1,2,3,4,5,6,7 \
  --resume-run ./runs-dsv4-2x4/<RUN_ID> \
  --arms orchestrated-prefetch --actions prefetch
```

---

## 5. Baseline 压力校验与调参指南（重要）

每组实验跑完后，**先检查 `summarize` 输出表中的 `baseline` 列**，确认测试确实运行在有代表性的多级缓存压力区：

| 检查项 | 理想区间 | 如果不达标怎么调 |
|---|---|---|
| **`Master SSD hit share (%)`**（SSD 命中字节占 DRAM+SSD 总命中字节的比例） | **35% – 75%** | **< 20%**：说明工作集基本留在 DRAM 里，压力偏轻 → 将 `--dram-gib-per-rank` 从 `12` 降到 `8`（总 DRAM 64 GiB），或将 `--concurrency` 提高到 `160`–`192`。<br>**> 85%** 且延迟剧烈抖动或出现大量错误：说明 DRAM 过小 → 将 `--dram-gib-per-rank` 提高到 `16`–`24`（总 DRAM 128–192 GiB），或将 `--concurrency` 降到 `96`。 |
| **`Linker fwd_wait (rank-seconds)`** 与 **`Master DRAM evicted keys`** | 均明显 `> 0` | 若两者接近 0，说明请求几乎全命中 GPU L1，没有触发外部缓存周转 → 适当提高 `--concurrency`（如 `160`）或降低 `--mem-fraction-static`（如 `1×TP8` 降到 `0.75`）。 |
| **`Request errors`** 与 **`cleanup.json`** | `Request errors = 0`，`live_group_members = []`，`ports_released = true`，`ssd_removed = true` | 若出现超时或 `Context overflow`，检查 `engine*.log`、`master.log`、`router.log` 和 `aiperf.log`；确认使用的是 `cc-traces-weka-062126-256k` 且 `--context-length 262144`。 |

> 注意：**`baseline` 和 `orchestrated` 必须使用完全相同的压力参数**。如果调整了 `--dram-gib-per-rank`、`--concurrency` 或 `--mem-fraction-static`，请新建一次配对运行，不要拿不同参数下的结果直接对比。

---

## 6. 指标口径说明

`run_bench.py summarize <RUN_DIR>` 同时列出稳态窗口和全程数据。

- `Window requests/s` 按采样窗口内成功完成的请求数计算。`Window TTFT` 统计窗口内发起且成功的请求，跟踪到收尾结束。窗口边界取自 `counter-times.json`。
- `Router cache candidates (%)` 是缓存候选路由决策占比。可结合 GPU 事件数、连续轮次落在同一 worker 的比例、TP0 的输入处理时间和排队时间排查退化。
- `Storage hints submitted` 统计各 rank 交给后台执行的预取提示，`shared` 统计复用已有提示的次数。历史记录没有这些计数器时，表中显示 `—`。
- `control` 代表 Router 控制请求，`queue` 代表 Engine 队首预取。`payload hinted` 按可恢复的前缀和末端窗口累计提示覆盖的字节。`payload loaded` 在提交提示的 rank 上按组件和页哈希匹配后续逐层加载，仅在首次匹配的加载成功时计入。重复提示按最近一次归属，每个 worker 的每个 rank 最多跟踪 65,536 个组件页。两项计数均按事件发生时间取窗口差值，可能跨窗口。实际提升量请看 `Master promotion completed`，不能据此推算节省的 SSD 读取量。
- `Engine queue <= 2 s, TP0 (%)` 是 TP0 上等待时间不超过 2 秒的请求占比。`PIN handoffs` 和 `PIN handoff timeouts` 取自收尾后的 `protection.json`，覆盖整段运行。超时表示交接时限届满时请求仍在队列中。
- PIN 统计按窗口内提交的消息 ID 去重。只有观察到 `protection_active` 才算确认生效。
- 每组的 `launch.json` 保存 UUID 分配和 Engine 的数字设备序号。启用编排时，`capabilities.json` 保存每个 worker 的能力。

1. **客户端整段回放指标（来自 AIPerf `profile_export_aiperf.json`）**：
   - `AIPerf requests/s (incl. drain)`、`Output tokens/s`：整体请求吞吐与生成 token 吞吐。
   - `TTFT avg / p50 / p95 (ms)`：首字延迟（衡量预取与缓存命中对 Prefill 阶段的直接加速）。
   - `TPOT p50 / AIPerf ITL (ms)` 与 `TPOT avg / engine (ms)`：Decode 阶段每输出 token 延迟（衡量同步读 SSD 停顿减少对解码节奏的改善）。
   - `E2E avg / p50 / p95 (ms)`：端到端请求延迟。
   - `Request errors`：失败请求数。AIPerf 省略该项时，从逐条 profiling 记录统计，包括收尾期间完成的请求。
2. **服务端稳态窗口指标（来自 `start-*.prom` 与 `stop-*.prom` 之差，默认 `180s → 1200s` 共 17 分钟）**：
   - `Prompt tokens`、`Generated tokens`：稳态窗口内所有 worker 合计处理的输入/输出 token 总量。
   - `Linker fwd_wait (rank-seconds)` / `avg (s/event)`：Engine 前向路径等待外部缓存加载的累计耗时与单次均值。
   - `Linker offload (rank-seconds)` / `avg (s/event)`：GPU 异步写回外部缓存的累计耗时与单次均值。
   - `Device cache hit rate (%)` / `Engine cached prompt tokens (%)`：GPU L1 命中率与 Engine 总前缀缓存命中率。
   - `Master DRAM hits` / `Master SSD hits` / `Master DRAM/SSD hit volume (GiB)` / `Master SSD hit share (%)`：Mooncake DRAM 与 SSD 命中次数、数据量与 SSD 占比。
   - `Master eviction events` / `Master DRAM evicted keys` / `Master SSD replica eviction requests`：缓存淘汰统计。

表中相对变化均以 `baseline` 为分母，命中率/占比指标以百分点（`pp`）表示。

---

## 7. 参数覆盖与 JSON 配置

所有运行参数可通过 `python3 benchmark/kv_orchestration/run_bench.py run --help` 查看，支持 CLI 参数、同名大写环境变量、JSON 配置文件三种方式设置（优先级：CLI > 环境变量 > JSON 配置 > 默认值）。

也可以使用 JSON 配置文件直接启动：

```bash
cat > dsv4_2x4.json <<'JSON'
{
  "model_path": "/models/DeepSeek-V4-Flash",
  "dataset_dir": "/data/agentx/agentx-full-256k",
  "num_workers": 2,
  "tp_size": 4,
  "dtype": "auto",
  "trust_remote_code": true,
  "page_size": 256,
  "context_length": 262144,
  "mem_fraction_static": 0.85,
  "dram_gib_per_rank": 12,
  "ssd_gib_per_rank": 256,
  "concurrency": 128,
  "duration_s": 1200,
  "warmup_s": 180,
  "mooncake_protocol": "rdma",
  "mooncake_local_host": "10.0.0.12",
  "mooncake_device": "mlx5_0",
  "ssd_dir": "/mnt/nvme/kv-linker-ssd",
  "extra_engine_args": "--moe-runner-backend marlin"
}
JSON

python3 benchmark/kv_orchestration/run_bench.py dry-run --config dsv4_2x4.json
python3 benchmark/kv_orchestration/run_bench.py run --config dsv4_2x4.json --output-dir ./runs-dsv4-2x4
```

---

## 8. 实验结果回收清单

跑完 `2×TP4` 和 `1×TP8` 后，请提供以下内容用于汇总与分析：

1. 两组实验各自的 `run_bench.py summarize <RUN_DIR>` 完整 Markdown 输出。
2. 每个 `RUN_DIR` 下的核心轻量文件（无需打包庞大的 `overlay/`、`mmap/` 或原始日志，除非排错）：
   - `settings.json`
   - `baseline/` 和 `orchestrated/` 各自的：
     - `launch.json`
     - `cleanup.json`
     - `counter-times.json`
     - `start-*.prom`、`stop-*.prom`、`registered-master.prom`
     - `profile/profile_export_aiperf.json`
     - 若有异常，请附带对应组的 `engine*.log`、`master.log`、`router.log`、`aiperf.log`。
