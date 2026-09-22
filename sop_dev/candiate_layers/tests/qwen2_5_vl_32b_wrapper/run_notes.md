# 本次实际运行：部分候补已确认，6 层容量待复核

2026-09-17，八张 H20，Qwen2.5-VL-32B BF16，8×TP1/DP1/PP1，原始多模态请求通过 round_robin router。SIDP 使用 FFN、compute/DMA/Event/coord_none 和原生 CUDA Graph。没有修改模型、框架、`start_server_sidp.py` 或 `run_test.py`。

本次完成工具与 Agent testcase 的实现及实际运行，**没有完成整个合法层数域的筛选**。停止原因是 `capacity_unresolved`，不是三次吞吐失败。已保留 4 层；6 层待复核；8、10、…、56 层尚未测量。

## 实测结果

| 每卡 fetch 数 | 最终 KV tokens/卡 | 确认结果 | 乐观总 token/s | 相对原生 |
|---:|---:|---|---:|---:|
| 0，关闭 SIDP | 50,227 | 各卡 B 区间上沿均为 5 | 1,055.64 | 基线 |
| 2 | 50,227 | 各卡 B 区间上沿均为 5；不保留 | 1,055.64 | 0% |
| 4 | 56,707 | 上沿 `[6,6,5,5,5,5,6,5]`；保留 | 1,134.79 | +7.50% |
| 6 | 63,187 | 第三轮发生一次回退，未确认稳定容量 | 不给出筛选值 | 未判定 |

吞吐列用实测 B 与 `max(T_origin, n×W/BW_ref)` 计算，是筛选参考，**不是已实测的 SIDP 吞吐收益**。原生各卡在 B=5 下的 forward 参考时间为 37.52–38.35 ms。每层 FFN 为 849,346,560 bytes；2/4 层的通信时间参考为 4.286/8.572 ms。两个接收 slots 使 2 层候补净释放为零，与实际 KV 不变一致。

共执行 10 轮、1,024 次请求，HTTP 均成功：原生三轮各 96 条；2 层两轮各 96 条；4 层两轮各 104 条；6 层三轮各 112 条。原生三轮的请求没有在第二个 run 重复执行，实际 trace 经校验后导入。

## 为什么停在 6 层

三轮 concurrency 分别为 72、88、104，逐卡支持的最高 B 为：

```text
c72_r1 : [6,6,6,6,6,6,6,6]，全部容量证据有效
c88_r2 : [6,7,6,6,6,6,6,6]，全部容量证据有效
c104_r3: [6,7,6,6,6,6,6,6]，rank 1 有一次请求回退
```

前两轮的整组最高边界仍在增长，故补第三轮。第三轮 rank 1 的 7 个请求继续 decode 时，KV 使用从 61,731 增长到 63,131 tokens，随后耗尽可用 KV。2026-09-17 10:33:26 UTC 的日志记录：

```text
KV cache pool is full. Retract requests. #retracted_reqs: 1,
#new_tokens_gained: 543, #new_token_ratio: 0.0980 -> 0.2902
```

随后 batch 从 7 降到 6，KV 使用降至 54,234 tokens。它是调度器处理 KV 不足的回退；请求最终完成。这个结果不能证明 B=7 是整个生成过程均可持续的无回退容量，也不说明 SIDP 的通信机制失败。

工具保持“无回退容量”的判据，没有事后调松阈值或把 6 层写成无收益。失败计数为 0；没有跳过 6 层继续拼凑三次失败。下一轮若继续摸容量，应先明确如何处理真实请求增长引发的回退，或在保持判据下增加复核；不能直接把瞬时 B=7 当作稳定上限。

## 原始证据与版本

- 原生原始运行：`check_logs/qwen_candidate_layers_v1`。
- 本轮运行：`check_logs/qwen_candidate_layers_v2`；远端根目录为 `/data00/kousaka/dp_comm_weight`，wrapper 已回收本地同名目录。
- [参考报告](golden/report.md)、[逐点数据](golden/candidates.json)、[归档清单](golden/archive.json)。
- [原生容量](golden/evidence/baseline/capacity.json)、[4 层容量](golden/evidence/n04/capacity.json)、[6 层第三轮逐卡摘要](golden/evidence/n06/c104_r3.trial.json)。
- 全部 worker 日志中，仅 `n06/worker_1.log:314` 出现这一次 KV 满导致的回退。原始 HTTP 结果、全部 trace 和日志的 SHA256 保存在归档清单，完整文件仍在运行目录。
- 每个候补结束都停止本任务登记的进程组；最后的 `n06/gpu_after_stop.json` 确认八张卡均无计算进程。

最初原生三轮的边界在 B=4–5 波动，逐卡严格相等无法确认。第二个 run 明确使用 `max_batch_variation: 1`，保留区间、取实测上沿并要求整组最高边界重复；所有其余测量条件不变。`baseline_import.json` 记录真实 trace 的校验和重分析来源。正常复现从新测原生组开始，不直接套用这个历史 baseline。

归档的 `executed_tools/` 是当时实测工具的精确版本。整理日志时发现原探针引用的调度器回退字段不是累计计数：当前工具已改为在真实 `ScheduleBatch.retract_decode` 返回处独立累计，并记录即时回退事件，防止预热前或最后一次 decode 后的回退漏报。上述历史结论由所有 worker 日志交叉核对，不依赖把该字段解释成累计值。修正有独立逻辑测试，未重跑整套八卡扫描。

归档之后，当前报告工具还增加了显式的 `search_complete`/未测层数字段，并修正曲线底部留白。golden 保留当时生成的输出，未改写为成功结果；当前工具仍能从固定 trial 摘要复核相同的容量、候补和停止决策。运行目录的 `products` 已用新版报告工具重新渲染，`evidence.json` 记录报告源码 hash；原始测量未改写。归档清单中的 `source_files_sha256` 是重渲染前的快照，历史产品以 golden 为准。

验证：15 项单元测试通过；`verify_reference.py` 对归档 hash、3 个层数的容量摘要/plan、原生 B/T 配对、吞吐公式和停止决策的复核通过。
