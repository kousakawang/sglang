# PyTorch IPC 是否必须等接收进程退出才能释放？

本次实测的 **PyTorch 2.11.0+cu130**（git `70d99e998b4955e0049d13a98d77ae1b14db1f45`）中，完整配对的普通 cudaMalloc IPC 路径能够在进程存活期间关闭导入映射，并允许发送端回收原始 allocation。它留下的额外 CUDA primary context，是另一个生命周期。手工调用 `_share_cuda_()` 而没有归还导出引用的情况，则会保留源 allocation，见下文补充实验。

这个结论限定于下面的实际版本、普通 allocation 和最小复现；不排除其他版本、allocator、残留引用或异常退出路径存在问题。前一轮只验证 Python tensor 弱引用失效和 allocated/reserved=0，尚不足以证明 IPC 映射已经关闭，本轮补齐了底层 storage 与物理回收的证据。

## 64 MiB 实验

[probe_torch_ipc_lifetime.py](probe_torch_ipc_lifetime.py) 使用两个进程：Owner 在 GPU1 创建 64 MiB tensor 并通过 PyTorch `reduce_tensor` 导出；Requester 在源设备上调用 PyTorch rebuild。Owner 保留原始 tensor，直到 Requester 完成导入对象的释放。

Requester 始终保持存活，依次观察：

| 阶段 | Python tensor 存活 | 底层 storage 已失效 | 原 IPC 指针查询 | 源卡 primary context active | Requester 在源卡的 NVML 占用 |
|---|---|---|---|---:|---:|
| 导入后 | 是 | 否 | 成功，device memory | 1 | 322 MiB |
| 删除导入 tensor + GC | 否 | 是 | 错误 1，invalid value | 1 | 322 MiB |
| 再执行 ipc_collect + empty_cache | 否 | 是 | 错误 1，invalid value | 1 | 322 MiB |

storage 使用 PyTorch `StorageWeakRef.expired()` 检查。指针只进行 `cuPointerGetAttribute` 元数据查询，**没有读取或复制释放后的地址**。发送端此时仍持有原始 allocation，排除了原始内存已被发送端提前释放的解释。

随后 Requester 通知 Owner 删除原始 tensor，执行 GC、ipc_collect 和 empty_cache；两进程此时依然存活：

- Owner allocated：67,108,864 → 0 bytes。
- Owner reserved：67,108,864 → 0 bytes。
- GPU1 设备 free：14,198,439,936 → 14,265,548,800 bytes。
- 设备空闲量恰好增加 **67,108,864 bytes = 64 MiB**。

因此，本例导入映射和源 allocation 都不需要等 Requester 进程退出才能释放。322 MiB 上下文开销与这块 64 MiB 数据内存可以独立观察，不能把它们混为一项。

原始结果：[lifetime.json](results_lifetime/lifetime.json)。验证与来源：[validation.json](results_lifetime/validation.json)、[运行环境](results_lifetime/runtime.json)。运行目录为 `check_logs/qwen_torch_ipc_lifetime/`。

## 当前版本源码

源码按远端 `torch.version.git_version` 获取，并核对了远端实际安装的 `torch/multiprocessing/reductions.py`：

- [Python reductions.py](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/multiprocessing/reductions.py)：`shared_cache` 保存 `StorageWeakRef`，并不通过强引用永久保活 storage。
- [StorageSharing.cpp，第 487–507 行](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/csrc/StorageSharing.cpp#L487)：导入 storage 的 deleter 重置用于持有 IPC allocation 的 `shared_ptr`。
- [CUDACachingAllocator.cpp，第 4509–4565 行](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/c10/cuda/CUDACachingAllocator.cpp#L4509)：handle 缓存使用弱引用；最后一个共享引用释放时移除缓存条目，普通 CUDA allocation 的清理路径调用 `cudaIpcCloseMemHandle`。

PyTorch 的 IPC 确实受跨进程引用计数、整个 allocation 的共享粒度、发送端存活和异常退出等约束。但“通过 PyTorch 打开一次，必然直到进程退出都不能释放”不符合本次版本的上述正常路径。官方文档也要求 consumer 尽早释放接收 tensor，并单独说明异常退出可能导致源数据滞留。[PyTorch 2.11 CUDA tensor sharing 文档](https://docs.pytorch.org/docs/2.11/multiprocessing.html#sharing-cuda-tensors)

对 SIDP，避免不需要的源设备 primary context 仍是此次显存优化方向；尚未修改生产框架。

## 补充：直接调用 untyped_storage()._share_cuda_()

用户指出的接口是：

```python
storage = data.untyped_storage()
handle = storage._share_cuda_()
```

前述 demo 的 `reduce_tensor` 最终也调用这个接口，TypedStorage 只转发到 UntypedStorage；所以两者不是互不相干的导出机制。不过，前述 demo 随后通过 `_new_shared_cuda` 消费导出信息，销毁接收 storage 时归还相应 IPC 引用，是**完整配对**的流程。

`_share_cuda_()` 本身不等价于只执行 CUDA 的 get-handle：它还包装源 storage 的 DataPtr，创建初值为 1 的跨进程引用计数。返回值包含 handle、offset、引用计数和 event 等信息。源对象销毁时，如果计数仍大于 0，底层 allocation 被放进待释放列表（limbo）；`ipc_collect()` 不会无条件释放仍被计数引用的内存。[导出实现](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/csrc/StorageSharing.cpp#L318)、[计数与 limbo 实现](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/csrc/CudaIPCTypes.cpp#L115)

新增 [probe_unpaired_share.py](probe_unpaired_share.py) 直接执行上面两行，**不创建接收端、不打开映射**，用 64 MiB allocation 实测：

| 阶段 | PyTorch allocated | reserved |
|---|---:|---:|
| 调用 `_share_cuda_()` 后 | 64 MiB | 64 MiB |
| `del data, storage` + GC + ipc_collect + empty_cache | 64 MiB | 64 MiB |
| 取消本次未被消费的导出引用，再 collect/empty_cache | 0 | 0 |

最后设备 free 完整增加 64 MiB。原始结果：[unpaired_share.json](results_lifetime/unpaired_share.json)。这复现了“手工导出后，删掉 tensor/storage 仍然不回收”的情形；原因是未归还的 IPC 引用，并不要求存在接收进程或导入映射。

脚本为清理这个**确定没有消费者**的测试，使用私有 counter-release API 取消一次未消费导出。这不是正式服务的通用释放办法：真实消费者仍持有映射时不得手动提前归还，必须先建立完整的生命周期协议。

因此当前有两类独立开销：未配对的导出引用会保留原始数据 allocation；完整配对收发后，数据可以释放，但额外 primary context 仍可能常驻。本次 SIDP 约 2.24 GiB 差额的上下文归因仍有独立证据——不导出任何 tensor，只初始化 peer 也能复现该量级开销。

复现未配对导出实验：

```bash
python3 sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/demo/probe_unpaired_share.py \
  --out check_logs/torch_ipc_unpaired_repro_01/result.json
```

## 复现

从工作区根目录执行。需要 Linux CUDA/PyTorch、nvidia-ml-py 和 GPU0/GPU1，暂时新增一个 64 MiB allocation 及诊断进程上下文。输出文件使用新路径。

```bash
DEMO=sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/demo
python3 "$DEMO/probe_torch_ipc_lifetime.py" \
  --demo-file "$DEMO/cross_gpu_copy.py" \
  --out check_logs/torch_ipc_lifetime_repro_01/lifetime.json
```

远端 wrapper 环境将 `python3` 替换为 `/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python`。两个脚本都作为显式文件参数传入，wrapper 会同步它们。本实验没有发送推理请求或停止已有模型服务。
