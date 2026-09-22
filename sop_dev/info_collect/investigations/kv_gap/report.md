# Qwen2.5-VL：结构节省与 KV 增量差额的归因

后续进展：默认 DMA/Event/coord_none 路径已经修复，完整模型实测收回了这里估算的约 2.24 GiB/卡。混合请求的严格输出验收尚有两处差异；见 [修复与验收报告](fix/report.md)。以下保留修复前调查时的结论与边界。

2026-09-16；Qwen2.5-VL-32B-Instruct BF16，8×H20，8 个独立 TP1/DP1/PP1 服务，DMA + Event + coord_none。PyTorch 2.11.0+cu130，驱动 535.161.08。本报告是 info_collect 完成后的追加调查，历史 golden 保持原样。

想直接阅读两种复制方式的代码，可先看 [独立双进程跨卡复制 demo](demo/README.md)：一个 Python 文件，A/B 分支、运行命令和实测显存输出都已整理。

追加的 tensor 释放实验也已完成：删除导入的 tensor 并执行 GC、ipc_collect、empty_cache 后，Python 对象已销毁、源卡 PyTorch allocated/reserved 均为 0，但 Requester 在源卡仍占 322 MiB，primary context 仍 active。直接 IPC 路径的该上下文始终 inactive。见 demo 的“补充验证”及 [原始记录](demo/results_release/torch.json)。这进一步将原因指向上下文常驻，而非 tensor Python 对象未释放。

## 结论

**约 2.24 GiB/卡的差额，主要来自当前 SIDP 初始化在其他 GPU 上建立的额外 CUDA 上下文及其驱动资源。** 权重确实释放了，但这部分空闲空间又被跨进程、跨卡的上下文占用，因此最终可分配给 KV 的空间减少。

当前每个服务对另外 7 张卡启用 peer access；每张卡因此承载另外 7 个服务的额外上下文。最小实验中，每次启用 peer 访问使目标卡设备空闲量减少 **325.6875–327.6875 MiB**。乘以 7 为 **2.2264–2.2401 GiB**，与历史实际差额 **2.2354–2.2393 GiB** 一致。

这是对主要原因的实验归因，不是对历史进程每个字节的完整账本。少量 IPC 元数据、allocator 粒度和初始化时序的差异仍未单独拆分。325–328 MiB 是当前环境实测值，不应作为所有 GPU/CUDA 版本的常数。

## 差额如何计算

数据来自原始 [plan_inventory.json](../../tests/qwen2_5_vl_32b_wrapper/golden/plan_inventory.json)，精确的逐 rank 摘要与证据 hash 保存在 [summary.json](results/summary.json)。所有容量使用二进制 GiB/MiB。

- 每层 FFN：849,346,560 bytes，即 0.791015625 GiB。
- 两个滚动 slot：1.58203125 GiB；结构净节省已经扣除了它们，不能再次扣除。
- 每个 KV token：262,144 bytes，即 256 KiB。
- Baseline 最终 KV：50,227 tokens/卡。

| Plan | 待通信层数/卡 | 结构净节省 GiB/卡 | 最终 KV tokens/卡 | 实际 KV 增量 GiB/卡 | 差额 GiB/卡 |
|---|---:|---:|---:|---:|---:|
| A：spread8 | 8 | 4.746094 | 60,495–60,511 | 2.506836–2.510742 | 2.235352–2.239258 |
| B：tail8 | 8 | 4.746094 | 60,495 | 2.506836 | 2.239258 |
| C：spread16 | 16 | 11.074219 | 86,415–86,431 | 8.834961–8.838867 | 2.235352–2.239258 |

层数从 8 增加到 16 后，差额基本不变，符合所有成员都会建立 peer 上下文的固定开销特征。不能用一个固定“权重节省转 KV 的百分比”描述它。

## 代码与日志证据

1. [sidp_manager.py](../../../../../../sglang/python/sglang/srt/layers/sidp/sidp_manager.py) 的 `_rebuild_tensor`（当前第 55–59 行）使用 `with torch.cuda.device(src_device)`，随后按源设备重建 PyTorch IPC tensor；setup 第 682/684 行调用它。这条路径会在 requester 进程中初始化源卡的上下文。
2. 同文件 setup 第 771–774 行遍历 `member_ordinals`，对所有其他成员调用 `enable_peer_access`，然后 prime routes。即使某个 plan 只从少数 owner 拉取权重，也会访问全部 7 个 peer。
3. [cuda_memcpy.py](../../../../../../sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py) 第 115 行直接调用 `cudaDeviceEnablePeerAccess(peer, 0)`。下面的独立实验复现了此调用产生的设备显存占用。
4. 当前 Plan C 进程快照中，每张卡都能看到 8 个模型 worker：一个本卡 worker，以及另外 7 个 worker 的约 322–340 MiB 占用。见 [enable_peers.json](results/enable_peers.json) 的 `trace[0]`。运行后的上下文还可能加载额外资源，因此不能拿运行后 340 MiB 简单反推历史 KV 分配时刻。
5. 原始 Plan A rank0 日志显示 `released non-local weight storage: logical=6.33 GB`，设备 free 从 27.15 增至 33.48 GiB，实际回收 +6.33 GiB；随后 KV 分配为 60,495 tokens。日志中的 `GB` 实际除以 1024³。对应原始文件为 `check_logs/qwen_sidp_adaptation_v1/plan_a_spread8/worker_0.log`。

KV 预算计算也与上述归因吻合：[kv_cache_configurator.py](../../../../../../sglang/python/sglang/srt/mem_cache/kv_cache_configurator.py) 第 1614 行先取设备实际空闲显存，然后减去 `pre_model_load_memory × (1 - mem_fraction_static)`。当前前后使用同一个 0.8 配置，SIDP 不重写 pre-load 基准。因此，并不是新释放显存又统一乘了 0.8；额外上下文直接降低了公式中的实际空闲显存。

[pool_configurator.py](../../../../../../sglang/python/sglang/srt/model_executor/pool_configurator.py) 的 `DefaultPoolConfigurator` 按预算除以每 token 字节数分配。原始日志中 CUDA Graph capture 位于 KV 分配之后，差额在 capture 前就已体现，不能归因于后续 Graph 占用。Baseline 与 SIDP 的 request table 配置相同，结构净节省中已扣除新增 rolling buffers。

## 小型控制实验

没有重启、杀死或修改现有模型服务。每个实验使用全新的诊断进程；进程退出后释放其 CUDA 上下文。设备显存用 NVML 观测，进程 ID 通过初始化前后的 PID 集合差识别，避免容器 PID 与宿主 PID 不一致。

### Peer 初始化：只分配 1 byte tensor

执行 [probe_peer_contexts.py](probe_peer_contexts.py)，先在 GPU0 初始化一个 1 byte tensor，再依次处理 GPU1–7。

| 独立模式 | 每个 peer 上诊断进程的 NVML 占用 | 观测 |
|---|---:|---|
| `query_peers`：只查询 peer 能力 | 0 MiB | 查询本身没有这份额外上下文开销 |
| `device_guard`：仅进入并退出源设备 guard | 322 MiB | 没有权重传输，也会产生源卡占用 |
| `enable_peers`：调用框架 enable_peer_access | 322 MiB | 无模型、无权重复制也能复现 |

`enable_peers` 的**设备空闲量**下降为 325.6875–327.6875 MiB/peer，略高于 NVML 归属到进程的 322 MiB。KV 预算依赖设备空闲量，应采用前一个口径。上述两条触发路径会复用进程在同一设备上的上下文，不能把它们当作两份 322 MiB 相加。

原始记录：[query_peers](results/query_peers.json)、[device_guard](results/device_guard.json)、[enable_peers](results/enable_peers.json)。

### IPC 对照：两个新进程复制 1 MiB

执行 [probe_ipc_mapping.py](probe_ipc_mapping.py)，owner 在 GPU1 保存 1 MiB 数据，requester 在 GPU0 使用框架现有的 `async_copy` 拉取，检查全部字节是否等于源数据。

| 路径 | requester 在源 GPU1 的占用 | 复制正确性 |
|---|---:|---|
| `torch`：当前源设备 guard + PyTorch IPC rebuild，再 enable peer | 322 MiB；import 后已出现 | 全部字节一致 |
| `raw`：在 requester 当前 GPU0 上直接 open driver IPC handle，不切源设备、不全量 enable | 0 MiB；复制后仍为 0 | 全部字节一致 |

原始记录：[ipc_torch](results/ipc_torch.json)、[ipc_raw](results/ipc_raw.json)。两种模式 requester 本卡占用相同：初始化 324 MiB，复制和校验后 382 MiB。实验重点是源卡额外上下文是否出现，并未测量完整模型的显存回收或通信性能。

Driver API 支持将导出的 IPC allocation 映射到当前设备地址空间；可以按需启用 peer 访问。生产实现还必须维护 allocation 生命周期和正确关闭映射。参考 [NVIDIA cuIpcOpenMemHandle 文档](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__MEM.html)。

诊断结束后，router 8080 和 worker 8100–8107 的 `/health` 全部返回 200；GPU 进程集合与实验前相同，没有诊断进程残留。见 [postcheck.json](results/postcheck.json)。健康检查不替代完整推理回归。

## 对收益评估和修复的影响

当前约 2.24 GiB/卡的占用应计入现有实现的容量预算，不能继续当作未知损耗，也不应当成 SIDP 算法必然需要的开销。按当前初始化方式，额外开销近似随 `(成员数 - 1)` 增长，这是基于代码和本次测量的推断；其他组规模尚未实测。

建议下一步同时处理两个入口：DMA 路径在 requester 当前设备上按所需 owner 导入原始 IPC pointer，避免源设备 PyTorch tensor rebuild；并移除该路径对全部成员的无条件 peer enable。仅删除后者仍可能被前者创建的上下文抵消。框架已有 raw IPC helper，但正式使用需要核对 handle 去重、allocation offset、源权重生命周期、关闭映射，以及 DMA + Event + CUDA Graph 的地址与同步契约。

**本次没有修改生产框架，也没有证明完整模型已经收回 2.24 GiB。** 小实验只证明当前环境存在避免源卡额外上下文的复制路径。后续应以相同 8 服务、相同 plan/Graph/请求重新比较最终 KV、输出和耗时。

若这部分开销能基本回收，理论空间约为每卡 **9,156–9,172 个 KV tokens**；Plan A/B 的 KV 增量有机会从约 2.51 GiB 接近结构净节省的 4.75 GiB。这是潜力估算，尚未实现。当前真实输入约 12k–14.6k prompt tokens，因此增加 9.2k KV tokens 不直接等于增加一个稳定并发；仍须经过后续容量实测与 decode 吞吐测试，才能判断收益。

## 复现

在有上述 CUDA/PyTorch 环境、GPU0–7 全部可见且有少量诊断显存余量的工作区根目录运行。每个命令单独启动新进程，不要在同一个 Python 会话内复用上下文。输出目录使用新路径，脚本拒绝覆盖已有输出。

```bash
set -e
PYTHON=(python3)
# 本次远端 wrapper 环境可以改为：
# PYTHON=(/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python)
PROBE=sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap
OUT=check_logs/qwen_kv_gap_repro_new
for MODE in query_peers device_guard enable_peers; do
  "${PYTHON[@]}" "$PROBE/probe_peer_contexts.py" --mode "$MODE" --out "$OUT/$MODE.json"
done
for MODE in torch raw; do
  "${PYTHON[@]}" "$PROBE/probe_ipc_mapping.py" --mode "$MODE" --out "$OUT/ipc_$MODE.json"
done
```

单进程 peer 探针最多在每张 peer GPU 暂时增加约 328 MiB；IPC 探针会初始化两个进程并加载少量校验 kernel。优先在安静时运行，避免其他 GPU 工作导致设备 free 差值混入噪声。精确字节数无需与本次相同，应检查额外源卡上下文是否出现、raw/torch 两种复制是否正确，以及退出后资源是否释放。
