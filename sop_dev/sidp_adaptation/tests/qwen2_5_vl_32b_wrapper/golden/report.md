# Qwen2.5-VL-32B SIDP 适配实测

评测就绪：**True**。8 个独立服务，通过相同 round_robin router 回放原始视频请求。
原始 temperature=0、max_completion_tokens=2048、EOS 保留；按请求索引比较完整 message 与 finish_reason。
运行目录：`/data00/kousaka/dp_comm_weight/check_logs/qwen_sidp_adaptation_v1`。FFN 使用模型原始精度；compute + DMA + Event、coord_none、原生 CUDA Graph。

| 部署 | 成功请求 | 输出与 baseline | 总耗时 s | 耗时比 | 每卡 KV token | 每卡 KV 增量 |
|---|---:|---|---:|---:|---|---|
| baseline | 16/16 | 参考 | 82.901 | 1.000 | 50,227 | — |
| plan_a_spread8 | 16/16 | True | 224.922 | 2.713 | 60,495–60,511 | 10,268–10,284 |
| plan_b_tail8 | 16/16 | True | 137.598 | 1.660 | 60,495 | 10,268 |
| plan_c_spread16 | 16/16 | True | 293.960 | 3.546 | 86,415–86,431 | 36,188–36,204 |

三类验收复用同一批端到端试验：A/B 同层数异分布，A/C 不同层数，所有方案与整组原生基线对比。
表中容量为所有 member/stage 的最小值至最大值，没有将 PP stage 容量相加。
逐卡容量、实际 owner/resident/fetch 清单及 Graph 证据见 [evaluation_readiness.json](evaluation_readiness.json)。

| 部署 | 各 member 正式请求数 | 实际 decode batch 集合 | 请求延迟 p50 / p95 (ms) |
|---|---|---|---:|
| baseline | [2, 2, 2, 2, 2, 2, 2, 2] | [1] | 24092.9 / 58529.0 |
| plan_a_spread8 | [2, 2, 2, 2, 2, 2, 2, 2] | [1] | 92149.9 / 130310.0 |
| plan_b_tail8 | [2, 2, 2, 2, 2, 2, 2, 2] | [1] | 42777.2 / 93046.8 |
| plan_c_spread16 | [2, 2, 2, 2, 2, 2, 2, 2] | [1] | 108411.8 / 169235.7 |

正式请求计数排除了启动 HTTP warmup。延迟分位数是本轮少量请求的描述值，未做重复实验或显著性检验。
总耗时包含真实多模态 prefill、调度与排空，是适配验证指标，不是纯 decode 吞吐或最优分布收益。
本案例 spread 仅表示接收侧按层位置分散，不保证源端均衡；每 member/forward 的 owner 计数已记录。
A 的 rank 1–7 均从 owner 0 拉取 8 层，存在源端集中。耗时差异需结合该布局解释，不能直接归因为模型适配错误。

## 异常与限制

- 本批请求未发现输出差异或运行错误。

本次测量只覆盖配置声明的模型精度、拓扑、请求集合和三份 plan；PP 未实测时不作已通过声明。
Graph capture 最大 batch 不代表该 batch 已执行真实请求；后续容量和分布搜索须验证新的实际工作点。
最后服务组：plan_c_spread16；当前仍存活：True。
原始证据保存在各 variant 目录，完整命令见 launch.json 与 trial.json。
