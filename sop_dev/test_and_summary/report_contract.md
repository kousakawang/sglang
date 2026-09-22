# 标准报告契约 v1

`summary.json.schema_version=1`，`stage=test_and_summary`。报告由已有证据生成，生成报告本身不执行测量。

| 字段 | 含义与计算 |
| --- | --- |
| `input_ranking` | distribution_opt 的显式 top3 次序 |
| `business_ranking` | 三套方案按本阶段合并业务输出吞吐降序 |
| `recommended_variant` | 最佳 SIDP 实测吞吐超过 baseline 时保留其名称，否则 baseline；仍须结合回退、验收范围和波动阅读 |
| `variants[].pooled_output_token_s` | Σcompletion_tokens / Σelapsed_s；不是每轮吞吐均值 |
| `gain_percent` | 100×(本方案合并吞吐 / baseline 合并吞吐 − 1) |
| `mean_elapsed_s`, `elapsed_range_s` | 整批请求完成时间均值及 min/max；不是纯 decode latency，也不是置信区间 |
| `per_rank[].kv_token_capacity_range` | 各次启动 server_info 的实际 KV 容量 |
| `per_rank[].decode_batch` | `#running-req` 的日志采样直方图、最小/最大、众数、按日志次数加权均值。不是时间权重或逐 forward 的均值 |
| `retractions` | 实际回退次数，保留在吞吐计算中，不隐去 |
| `trials[]` | 每轮输入/输出 tokens、成功失败、summary 时间及客户端进程墙钟、请求 latency 百分位 |
| `verification` | full/compact、实际执行的检查、消费文件 SHA、原始结果 SHA、upstream ranking SHA |

`full` 读取并核对原始响应和客户端日志哈希、请求索引与逐请求 usage、完整 worker 的 HTTP 数量。`compact` 只核对冻结 manifest、保存的 trial/summary 及布局/配置；原始响应内容和 worker 日志未附带时不能声称重新检查过它们。

## 布局契约

`layouts.json` 以 variant 名称为键。每个 `ranks[].cells[]` 对应一个层的计算位置：

- `symbol=C`、`source_rank=null`、`recv_buffer=null`：FFN 本地常驻，包括自身 owner 层。
- `symbol=<rank_ID>`：从该源拉取 FFN 权重，计算仍在本卡执行。
- `recv_buffer=1` 为红色（slot0），`recv_buffer=2` 为蓝色（slot1）。按升序 fetch 列表索引 `j%2`，不按 layer_id 或 source_rank 奇偶。
- 当前 `source_rank=layer_id%world_size`，全组 rank 是 SIDP member rank，不是 TCP 端口或任意物理 GPU 编号。物理映射由实验配置保存。
- owner 与 fetch 合法性、rank 完备性和 runtime resolved layout 必须先验证。
- `receiver_to_source_layer_counts[r][o]` 表示接收方 r 在一次 forward 中从源 o 拉取几层；`receivers_per_source` 表示非零接收方数量。这里只描述拓扑和逻辑轮次，不推断固定时间内流量、时间对齐或实际争用耗时。

当前两 buffer 规则依据 `sidp_manager.py` 的 `_build_plan_schedule` / `_alloc_buffers`；首个 fetch 的数据可在上一 forward 尾部预取。报告中的颜色是按框架规则推导的 buffer 身份，不是 Nsight 观测的硬件通道。

每个候选必须产出 SVG、纯文本 C/数字串和精确 layer/source/buffer 表。SVG 中每格包含 data-rank/data-layer/data-buffer，可用于离线核对。baseline 全部为 C。源 rank 数字 0 不能误画成 C。

报告主文使用 `figures/layout_comparison.svg`：同一个 rank 的各方案相邻，共用层号坐标，baseline 的相同全 C 行单列。合并图每格另带 data-variant；单方案 SVG 保留为链接，避免正文反复插入多张图。

## 复测入口

`retest/` 保存由原服务/请求配置派生的 JSON（也是合法 YAML）：baseline、每个已测方案及 all。各方案显式绑定本报告 plan，不重新生成布局；单独方案只保留原配置中该方案的 blocks/repetitions，all 保留完整原顺序。报告列出 run_business.py 的实际调用、direct/custom 入口、全部同步文件、新运行目录及结果查询位置。格式生成器不调用服务或客户端，不修改已有指标、排名或证据。

## 结论与未完成处理

完整 baseline/三套候选或必要证据缺失、输入/计划不匹配、请求失败时，工具报错，不为部分结果生成正式排名。图和数字只反映已有测量；此轮 output_validation=runtime_only 不允许写“所有输出逐 token 相同”。与 baseline 比较要保持相同部署和请求，并区分分布优化的 decode 指标与最终业务吞吐。
