# IPC 显存修复：容量已验证，混合请求的严格输出验收未通过

2026-09-16，Qwen2.5-VL-32B-Instruct BF16，8×H20，8 个独立 TP1/DP1/PP1 服务。保持原有 compute + DMA + Event + coord_none、两滚动 slots、原生 CUDA Graph 和多模态请求配置。

**显存问题已经修复并实测确认。** 三个 plan 中，结构净节省均逐卡完整转为 KV；此前约 2.24 GiB/卡的差额消失。**尚未把这次运行标为可进入下一阶段**：原始混合请求中，tail8 和 spread16 各有同一条请求的文本差异。补充受控重放与原生服务一致，但不足以完全归因或撤销原始失败。

## 实现

- `sidp_manager.py`：默认 identity/compute/DMA/Event/coord_none 使用 wire v4 的原始 Driver IPC 描述；不调用 PyTorch `_share_cuda_()`，不重建源设备 Tensor，不全量 enable peer。映射始终在接收卡当前 context 打开。
- `weight_codec.py`：使用仅供复制的 `IpcTensorView`，只持有指针和布局。计算仍使用本地接收 tensor。
- `cuda_memcpy.py`：描述包含 allocation 边界；补充 `cuIpcCloseMemHandle`。Manager 按 owner/handle 去重，校验 shape/dtype/offset/字节数；源权重和导入映射保留到服务结束。

没有添加 forward 内的 host 投票、device barrier 或动态带宽协调；Event pipeline 和模型计算顺序保持原有实现。其他 transport/协调/codec 路径沿用原实现。本次只实测上述 Qwen PP1 组合，不宣称 PP 或其他后端已验证。

## 每卡 KV 的实际变化

每个 KV token 为 262,144 bytes；FFN 每层为 849,346,560 bytes，两个 rolling buffers 为 1.58203125 GiB。

| 部署 | 修复前 KV tokens/卡 | 修复后 KV tokens/卡 | 相对原生的实际 KV 增量 | 结构净节省减去 KV 增量 |
|---|---:|---:|---:|---:|
| 原生基线 | 50,227 | 50,227 | 0 | 0 |
| A：spread8 | 60,495–60,511 | 69,667 | 4.74609375 GiB | 0 bytes |
| B：tail8 | 60,495 | 69,667 | 4.74609375 GiB | 0 bytes |
| C：spread16 | 86,415–86,431 | 95,587 | 11.07421875 GiB | 0 bytes |

表中修复后的数值在全部 8 张卡上一致。相对修复前，每卡多出 9,156–9,172 KV tokens，即 **2.2353515625–2.2392578125 GiB**。这是最终 pool token capacity 的实测变化，不是用 mem_fraction_static 乘结构字节数推算。

重启前，8 个模型 PID 各出现在全部 8 张 GPU 上；修复后三种 plan 在服务 ready 和请求结束时，都没有出现在多张卡上的 GPU 进程。每卡只剩本卡模型及多模态相关进程。日志记录 `weight IPC=requester_context_raw`、`torch_peer_views=0`。原始 NVML 快照和逐卡计算在 [results](results/summary.json)。

回收空间已被 KV pool 使用，因此不应期待 nvidia-smi 总占用同时降低约 2.24 GiB。它也不自动等于增加一个稳定请求并发，后续仍需容量实验。

## 原始混合请求回归

每种部署通过同一个 round_robin router 运行原始 16 条视频请求，两波、每波并发 8，保留 temperature=0、EOS 和 max_completion_tokens=2048。全部 64 条请求成功，所有服务都有正式请求和 native CUDA Graph decode 证据，实际 decode B=1，三个 plan 均与配置一致。

| 部署 | 修复前总耗时 s | 本次总耗时 s | 与本次基线逐条比较 |
|---|---:|---:|---|
| 原生基线 | 82.901 | 82.031 | 参考 |
| A：spread8 | 224.922 | 224.446 | 16/16 一致 |
| B：tail8 | 137.598 | 134.639 | 15/16 一致，index=11 不同 |
| C：spread16 | 293.960 | 210.328 | 15/16 一致，index=11 不同 |

这是含 prefill、排队和排空的单次端到端回归，不能据此声称 decode 吞吐提高；C 的耗时变化也未做重复归因。原始结果保存在 `check_logs/qwen_sidp_ipc_fix_v1`，严格判定保留 `ready=false`，见 [evaluation_readiness.json](results/evaluation_readiness.json)。其中 `final_service_alive` 是报告生成当时的状态，之后失败清理已停止整组服务，以文末 postcheck 为最终状态。

index=11 的基线/A 生成 741 tokens，B/C 生成相同的另一份 747-token 文本；差异涉及部分解释措辞，不能当作完全相同。没有修改比较器、忽略该请求、重试直到通过或覆盖失败记录。

## 对 index=11 的受控重放

随后分别启动相同配置的原生组和 tail8 组；每个服务直接接收这一条原始请求，每轮先 flush_cache，8 个服务同时发起，连续两轮。32 次请求完整 `message + finish_reason` 全部一致，均为 761 tokens。两种部署的输出 hash 均为：

```text
7dbba664ca14…（完整 SHA256 见 controlled_replays.json）
```

prompt tokens 始终为 14,134，video tokens 为 6,460，响应报告 cached_tokens=0。原生组自身在混合请求与独立重放之间也出现 741 → 761 的输出变化，说明“温度为 0”不足以让这套默认执行在不同运行历史下始终返回同一份文本。

这支持进一步检查默认推理的缓存/执行路径与数值确定性；**尚未证明混合请求中的两处差异具体由哪一项引起，也不能仅凭这组重放排除全部 SIDP 状态问题**。框架存在 `--enable-deterministic-inference`，但本次没有偷偷开启它改变测试条件。后续若采用该模式，应同时重跑匹配的原生和 SIDP 基线，单独记录执行条件，不能混用默认性能曲线。

重放命令和每条输出 hash 见 [controlled_replays.json](results/controlled_replays.json)，原始响应和日志在 `check_logs/qwen_sidp_ipc_replay_v1`；工具为 [replay_request.py](replay_request.py)。

## 验证与交接状态

- 单元回归：27 passed，覆盖新 IPC allocation 去重、offset/布局拒绝、context 检查及关闭幂等，并回归既有 scheduler/flag 用例；旧 fixture 补了 `coord_mode=False`。
- 完整模型：容量回收、三份 plan、生效日志、原生 Graph 和请求成功均已验证；严格混合输出检查存在上述两处失败。
- 受控重放：32/32 输出一致，但保留原始严格失败，不将其自动降级为通过。
- 旧报告及 info_collect golden 未覆盖，也未发布新的可用于下一阶段的 golden。新增容量数值仅作为本次修复的测量证据。
- 两轮测试的服务均已停止，最终设备/HTTP 检查见 [postcheck.json](results/postcheck.json)。

修复与测试入口见 [README](README.md)。下一阶段尚未开始；先明确混合请求输出差异的原因或验收方式。
