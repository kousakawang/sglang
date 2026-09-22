# 跨卡 memory copy：两种 IPC 导入方式的小 demo

[cross_gpu_copy.py](cross_gpu_copy.py) 是一个独立 Python 文件，不依赖 SGLang。两个进程、两张卡，复制 1 MiB 数据，对比**接收进程在源卡上的额外显存占用**。已在本次 8×H20 环境运行成功。

先看脚本顶部的 `run_one()`：A/B 分支是核心区别。文件后半部分主要是 CUDA API 的 ctypes 绑定和显存打印。

## 场景

- **Owner 进程**在 GPU1 上持有源数据，并导出 IPC handle。
- **Requester 进程**在 GPU0 上创建目标 buffer，把 GPU1 上的数据复制到 GPU0。
- handle 是描述远端 allocation 的元数据；通过 Pipe 传递 handle 时不会传递 GPU 数据。
- 两条路径最后调用完全相同的 `cudaMemcpyAsync`，并使用 CUDA event 等待完成，再逐字节校验非恒定数据。

这里使用两个独立进程，是为了复现 SIDP 多个独立服务之间共享权重的情形。Owner 自己在 GPU1 上的正常占用始终存在；我们观察的是 **Requester 是否也在 GPU1 上新增占用**。

## 核心代码的区别

**A：当前 SIDP 使用的 PyTorch IPC 导入方式。** Requester 先在源卡上重建一个 tensor，再回到 GPU0 复制。

```python
# Requester 当前在 GPU0；payload 来自 Owner 的 reduce_tensor(source)。
rebuild, rebuild_args = payload
with torch.cuda.device(1):          # 在 Requester 进程里切到源 GPU1
    remote_view = rebuild(*rebuild_args)
source_pointer = remote_view.data_ptr()
# guard 退出后回到 GPU0，但 GPU1 的 CUDA 上下文仍然存在。
api.enable_peer(1)
```

进入源设备 guard / 按源设备重建 tensor，会让 Requester 初始化自己在 GPU1 上的 CUDA 上下文。Owner 的 GPU1 上下文和 Requester 的 GPU1 上下文分属不同进程，不能当成同一份运行环境。

**B：在 Requester 当前 GPU0 上直接导入原始 IPC handle。** 导入返回的是本进程可用的指针；此时数据仍存放在源 GPU1 上。

```python
# Requester 始终在 GPU0；payload 来自 Owner 的 cuIpcGetMemHandle。
imported_base = api.open_ipc(payload['handle'])  # cuIpcOpenMemHandle
source_pointer = imported_base + payload['offset']
```

`cuIpcOpenMemHandle` 将远端 allocation 映射到当前设备地址空间，使用 `CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS` 按需建立访问。当前实验中，这条路径没有在 GPU1 上创建 Requester 的那份额外显存占用。[NVIDIA API 文档](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__MEM.html)

**后续复制代码完全相同：**

```python
stream = torch.cuda.current_stream(0)
api.copy(dst.data_ptr(), source_pointer, dst.nbytes, stream.cuda_stream)
# api.copy 内部是 cudaMemcpyAsync(..., cudaMemcpyDefault, stream)。
finished = torch.cuda.Event()
finished.record(stream)
finished.synchronize()
```

因此区别主要出现在**导入和上下文初始化阶段**。这是对当前两条具体路径的比较；不能概括成“所有 PyTorch 跨卡复制都必然多占 322 MiB”。直接 IPC 映射也有管理开销，实验中的 0 表示 NVML 没有报告 Requester 在源卡上的进程显存占用。

## 运行

依赖：Linux、CUDA 版 PyTorch、`nvidia-ml-py`（Python 中导入名为 `pynvml`），以及两张支持 peer IPC 的 GPU。本机 macOS 没有对应 GPU，需要使用已有远端 wrapper；Agent 已在 GPU 服务器上时直接用 `python3` 即可。无需安装 SGLang 或加载模型。

在工作区根目录执行，`--out-dir` 选一个尚不存在的目录：

```bash
python3 sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/demo/cross_gpu_copy.py \
  --src 1 --dst 0 --mib 1 --out-dir check_logs/cross_gpu_copy_repro_01
```

本次 wrapper 环境的等价命令：

```bash
/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python \
  sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/demo/cross_gpu_copy.py \
  --src 1 --dst 0 --mib 1 --out-dir check_logs/cross_gpu_copy_repro_01
```

默认 `--mode both`，依次为 A/B 创建全新的进程，防止 A 留下的上下文污染 B 的测量。可以通过 `--mode torch` 或 `--mode raw` 单独运行一种路径。`--src/--dst` 是当前进程可见的 CUDA 编号；测量使用设备 UUID 对应到 NVML，避免 CUDA 编号重排导致看错物理卡。本次未覆盖 MIG/MPS 配置。

脚本只操作自身创建的 buffer 和进程，不停止已有服务。每种模式结束前先等待复制完成、释放导入引用，再允许 Owner 退出；raw 路径使用 `cuIpcCloseMemHandle` 关闭映射。

## 初版实测输出

2026-09-16，H20，PyTorch 2.11.0+cu130，driver 535.161.08，GPU1 → GPU0，1 MiB。

```text
torch: owner cuda:1 -> requester cuda:0, 1 MiB, all bytes equal: True
  stage                 requester@dst MiB  requester@src MiB
  requester_ready                  380.000              0.000
  after_import                     380.000            322.000
  after_peer_enable                380.000            322.000
  after_copy                       380.000            322.000

raw: owner cuda:1 -> requester cuda:0, 1 MiB, all bytes equal: True
  stage                 requester@dst MiB  requester@src MiB
  requester_ready                  380.000              0.000
  after_import                     380.000              0.000
  after_copy                       380.000              0.000
```

读最后一列即可：**A 在导入阶段多出 322 MiB，B 为 0；两者最终都复制成功。** A 的 `after_peer_enable` 仍为 322 MiB，因为重建 tensor 时上下文已经建立，不会再多算一份。

这里按 NVML 的进程归属统计 MiB。前一份归因报告中的约 326 MiB 是设备 free 的减少，口径略有不同。本卡 380 MiB 包含上下文、目标 buffer、初始化 kernel 等，两种模式相同；不能把它理解为 1 MiB 的数据实际需要 380 MiB 存储。

产物为 `torch.json`、`raw.json` 和 `lifecycle.json`，包含阶段快照、复制正确性、环境版本、进程退出前后的 GPU 进程集合。本次实际产物来自 `check_logs/qwen_cross_gpu_copy_demo_v2/`，原样归档在 [results](results/)；结束后没有新增 GPU 进程残留，原有 GPU 进程集合保持一致。

## 补充验证：是否只是重建的 tensor 没释放？

当前脚本在复制完成后增加了释放观测，并使用只读 Driver API `cuDevicePrimaryCtxGetState` 查询 **Requester 自己在源卡上的 primary context**。查询不会切换到源设备来初始化上下文。Owner 的正常源卡上下文始终存在，不在这个指标内。

对 A 路径，先删除 `remote_view` 并执行 `gc.collect()`，用弱引用确认 Python tensor 对象已销毁；然后在已经初始化的源卡上下文中执行 `torch.cuda.ipc_collect()` 和 `torch.cuda.empty_cache()`。对 B 路径，直接关闭 IPC mapping，始终不切换到源卡。

2026-09-16 的补测结果：

| Requester 状态 | 在源卡的 NVML 占用 | 源卡 primary context active |
|---|---:|---:|
| A：导入 tensor 前 | 0 MiB | 0 |
| A：导入后 | 322 MiB | 1 |
| A：删除 tensor + GC，弱引用已失效 | 322 MiB | 1 |
| A：再执行 ipc_collect + empty_cache | 322 MiB | 1 |
| B：导入、复制及关闭 IPC 后 | 0 MiB | 0 |

A 清理后，源卡 PyTorch allocator 的 **allocated=0、reserved=0**。因此，这份开销不能解释为 Python tensor 对象一直没有被释放：对象已销毁，而初始化出来的 CUDA primary context 仍然保留。tensor 和 CUDA context 的生命周期是两个层次，删除 tensor/清理 allocator 不会随之销毁整个上下文。上下文状态查询及其独立的 release/reset API 可见 [NVIDIA primary context 文档](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__PRIMARY__CTX.html)；demo 没有执行 context reset。

这支持把问题定位为当前 SIDP 的 IPC 初始化路径带来的额外上下文开销；它没有证明 PyTorch 的 tensor 析构存在泄漏 bug。你在 C++ 中直接获取 handle、在接收进程当前设备上打开的用法，对应 B 路径。区别来自 API 和上下文选择，Python 的 ctypes 也能调用相同的 Driver API。

补测产物来自 `check_logs/qwen_cross_gpu_copy_demo_v3_release/`，原样保存在 [results_release](results_release/)，与初版结果分开。两条路径的复制依然全部正确；实验结束后 GPU 进程集合恢复原样。当前脚本会打印新增的释放阶段及 `source_ctx_active` 列。

**进一步区分底层 IPC 映射与 Python 对象：** 弱引用失效本身不足以证明映射已关闭。后续 [64 MiB IPC 生命周期实验](ipc_lifetime.md) 又验证了 storage 失效、原导入指针失效，以及两个进程都保持存活时发送端完整回收 64 MiB。因此，当前版本这条普通 IPC 路径并不必然将源 allocation 保留到接收进程退出；剩余 322 MiB 上下文占用应单独计算。

这只验证 IPC 导入方式的显存区别和单次复制正确性，没有测带宽、完整模型、CUDA Graph 或 SIDP 的实际 KV 回收。与完整模型差额的关系见 [归因报告](../report.md)。
