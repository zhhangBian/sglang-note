# AgentX KV cache orchestration benchmark

## 快速开始（单分支一键克隆与测试）

本目录随汇总分支 `feat/kv-orchestration-all-in-one` 提供，已同时包含：
- Engine 通用 KV 控制面（[#57065](https://github.com/sgl-project/sglang/pull/57065)）
- Engine Direct Linker + Session Radix Tree GPU `PIN` 与 Mooncake SSD `PREFETCH` 执行后端（[#54180](https://github.com/sgl-project/sglang/pull/54180)）
- Router 能力驱动 KV 编排器 `sgl-kv-orchestrator`（[#54181](https://github.com/sgl-project/sglang/pull/54181)）
- 本目录 `benchmark/kv_orchestration/` 模型可配置端到端压测脚本（在仓库内运行时自动识别 `--sglang-dir` 与 `sgl-router/target/release/sgl-router`）

```bash
# 1. 克隆汇总分支
git clone -b feat/kv-orchestration-all-in-one https://github.com/zhhangBian/sglang-note.git
cd sglang-note

# 2. 编译 Router release 二进制
(cd sgl-router && cargo build --release --bin sgl-router)

# 3. 先 dry-run 核对命令，再跑真实 Baseline vs Orchestrated 对比（DeepSeek 1xTP8 示例）
bash benchmark/kv_orchestration/presets/deepseek_v3_1x8.sh dry-run \
  --model-path /path/to/DeepSeek-Model \
  --dataset-dir /path/to/agentx-pool \
  --ssd-dir /mnt/nvme/kv-linker-ssd

bash benchmark/kv_orchestration/presets/deepseek_v3_1x8.sh run \
  --model-path /path/to/DeepSeek-Model \
  --dataset-dir /path/to/agentx-pool \
  --ssd-dir /mnt/nvme/kv-linker-ssd

# 4. 生成 Baseline vs Orchestrated Markdown 对比汇总表
python3 benchmark/kv_orchestration/run_bench.py summarize ./runs/<run-id>
```

---


这个包在一台 Linux GPU 节点上回放同一批 AgentX 会话，比较启用 KV 编排后请求延迟、吞吐和缓存读写的变化。每组实验都会启动独立的 Mooncake Master、metadata server、一组 SGLang Engine 和一个 sgl-router。所有 worker 共享本组的 Master。基线也使用 Session Radix Cache、Mooncake Linker、SSD offload 和相同的路由策略。默认的编排组通过 Router 预取 SSD 上的 KV 到 DRAM，并在成功的非末轮请求后将 GPU 上的 KV 保护 2 秒。

## 运行环境

- 在集群调度器分配的**同一台节点**上启动脚本。每个 worker 加载一个模型副本，使用连续分配给它的 `tp_size` 张卡。比如 `--gpus 4,6,5,7 --num-workers 2 --tp-size 2` 会分成 `4,6` 和 `5,7` 两组。各组的 GPU 显存都须能容纳模型分片、KV cache 和运行时缓冲区。
- Engine 须支持 `--enable-unified-cache-external-linker`、Mooncake 和 `--kv-control-config`；Router 须支持 `--kv-orchestration-config`。可用参考实验的 SGLang Engine `1bddfadf7e` 和 Router `8039f4cf3b` 核对接口。选用其他模型时，Engine、GPU 和 attention backend 也须支持该模型的注意力实现及权重格式。
- 在 Engine 的 Python 环境中安装匹配的 SGLang、CUDA kernels 和 Mooncake（参考实验使用 0.3.14），并提供支持 SSD offload 的 `mooncake_master`。如果从源码加载 SGLang，传入包含 `python/sglang/` 的仓库根目录。端口 28740–28743 和从 28744 起每个 worker 对应的一个端口须空闲。
- 客户端使用 [AgentX harness](https://github.com/SemiAnalysisAI/agentx-harness/tree/18015a2d77a6077bee9750c6929a889d52c7df54) 的 AIPerf。可用 Python 3.12 安装这个版本。运行时会复制该安装中的 AIPerf，用 GNU `patch` 应用 worker 的数据就绪修复，再加入生命周期记录、固定 cache-bust 标记和原始输出预算。源码不匹配时会停止。客户端与 Engine 使用不同 venv 时，指定 `--aiperf-bin /path/to/client-venv/bin/aiperf`；overlay 和 observer 会使用它同目录的 `python`。
- 准备本地模型目录（含完整权重、配置、`tokenizer.json`）和 AgentX 数据池（含 `manifest.json`、`weka/*.json`）。启动时会从每棵会话树提取每轮的输出预算。若 manifest 有 `accepted` 字段，启动器也会校验树集合、文件名及其中记录的 SHA-256。换 tokenizer 后，请检查回放导出的 context overflow 和请求错误。

## 配置与启动

在本目录执行以下命令，把示例路径换成本机路径：

```bash
export PYTHON_BIN=/opt/sglang-venv/bin/python
export AIPERF_BIN=/opt/agentx-venv/bin/aiperf
export ROUTER_BIN=/opt/sgl-router/bin/sgl-router
export SGLANG_DIR=/src/sglang
export DATASET_DIR=/data/agentx/development-qualified
export SSD_DIR=/mnt/nvme/kv-linker-ssd
export MOONCAKE_LOCAL_HOST=10.0.0.12
export MOONCAKE_DEVICE=mlx5_0

# Qwen3-32B: two BF16 replicas, TP2, YaRN 128K, concurrency 61
export MODEL_PATH=/models/Qwen3-32B
presets/qwen3_32b_2x2.sh dry-run --gpus 0,1,2,3
presets/qwen3_32b_2x2.sh run --gpus 0,1,2,3

# DeepSeek: one TP8 replica or two TP4 replicas on the same eight GPUs
export MODEL_PATH=/models/DeepSeek-V3
presets/deepseek_v3_1x8.sh dry-run --gpus 0,1,2,3,4,5,6,7
presets/deepseek_v3_1x8.sh run --gpus 0,1,2,3,4,5,6,7
presets/deepseek_v3_2x4.sh run --gpus 0,1,2,3,4,5,6,7
```

DeepSeek 预设使用原生 128K 上下文、`--dtype auto` 和 `--trust-remote-code`，保留权重配置中的量化设置。使用 V4 或 R1 时，将 `MODEL_PATH` 指向相应的 checkpoint。预设显式选择 FA3；可在脚本末尾追加 `--attention-backend flashmla` 或 `--attention-backend ''`（由 SGLang 选择）。128K 指 131072 tokens。每个预设默认执行 `dry-run`，输出由 argv 数组和环境变量组成的 JSON。如果本机没有足够多的卡，可以给 dry-run 显式传入目标节点的 GPU 编号来预览命令。

`run` 和 `dry-run` 的选项、默认值可用 `python3 run_bench.py run --help` 查看。每个选项均可通过 CLI、同名大写环境变量或 JSON 配置设置，优先级依次降低。例如 `--tp-size` 对应 `TP_SIZE` 和 JSON 键 `tp_size`。省略 GPU 列表时，启动器按照 `CUDA_VISIBLE_DEVICES` 的顺序选卡；没有设置掩码时会查询 `nvidia-smi`。实际运行会排除已有计算进程的 GPU。

```bash
cat > bench.json <<'JSON'
{
  "model_path": "/models/DeepSeek-R1",
  "dataset_dir": "/data/agentx/development-qualified",
  "num_workers": 1,
  "tp_size": 8,
  "trust_remote_code": true,
  "mooncake_protocol": "tcp",
  "mooncake_local_host": "127.0.0.1",
  "mooncake_device": "",
  "ssd_dir": "/mnt/nvme/kv-linker-ssd"
}
JSON
# Start a fresh shell or unset conflicting environment overrides.
python3 run_bench.py dry-run --config bench.json
python3 run_bench.py run --config bench.json --output-dir ./runs
python3 run_bench.py summarize ./runs/RUN_ID
python3 run_bench.py run --config bench.json --resume-run ./runs/RUN_ID \
  --arms orchestrated-pin --actions pin
```

默认使用 RDMA、设备 `mlx5_0` 和自动检测到的非回环 IPv4；有多块网卡时应指定 RDMA 网卡对应的本机地址。TCP 默认使用回环地址和空设备名。每个 rank 默认贡献 48 GiB DRAM，每个 SSD 写入 rank 的逻辑和物理容量上限均为 160 GiB。请在本地 NVMe 上为所有写入 rank 预留空间，并在主机内存预算中计入每个写入 rank 的 16 GiB offload buffer。worker 的 SSD 目录彼此独立。回放前会校验 Master 中已注册 segment 的容量和数量（至少每个 worker 一个），并确认每个 worker 已创建 rank 目录。MLA 的 KV 在 TP rank 间复制时，可由每个 worker 的 rank 0 单独写 SSD。

`--json-model-override-args` 和 `--kv-control-cache-limits` 接受 JSON 对象，`--extra-engine-args='--flag value'` 会按 shell 引号规则拆成独立参数。每次运行会打印新目录的位置，组内保留启动参数、日志、生命周期事件和指标。续跑本包创建的目录时，请沿用原模型、数据、GPU 和回放参数，给新组取一个以 `orchestrated` 开头的名字。已有组（含失败记录）会保留。

## 指标

AIPerf 的吞吐、TTFT、ITL p50 和客户端缓存命中率来自整次 profile 导出。Engine 和 Master 使用两次 Prometheus 快照之差：默认从 profiling 第 180 秒到第 900 秒，共 12 分钟。多 worker 的 prompt 和 generation token 数直接求和；Engine 平均 TPOT 用各 worker 的耗时增量总和除以样本数增量总和。Linker 的累计时间按 rank 求和，多个 rank 同时等待时可能超过墙钟时间；表中另列每个事件的平均耗时。

Engine 缓存命中率按已缓存的 prompt tokens 占比计算，device 行只统计 GPU 命中。Master 的 DRAM/SSD hits 统计副本查询命中次数。淘汰操作数、被淘汰的 key 数和 SSD 副本淘汰请求数各占一行。每个 `orchestrated*` 组单独与 baseline 比较，数值变化以 baseline 为分母，命中率变化用百分点（pp）。缺少指标或相对变化的分母为零时显示 `—`。表中也列出 AIPerf 请求错误数。若归档中保留了生命周期日志，汇总器会核对请求派发、完成、导出和清理记录，并标出不完整的实验。
