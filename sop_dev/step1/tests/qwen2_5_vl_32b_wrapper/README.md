# Qwen2.5-VL-32B：当前 Step 1 复现案例

本案例保存当前任务的实际环境和实验配置：本地 Agent 通过 Python wrapper，在远端容器的 GPU 0 上运行 Qwen2.5-VL-32B，TP1/DP1/PP1、无 SIDP，使用原始视频请求。关键启动和请求参数已显式写入命令。

## 如何复现

1. 确认当前工作区、wrapper 连接及容器可用，GPU 0 / 8080 上待重启的服务属于本实验。模型、JSONL、媒体缓存和间接依赖使用容器中的文件。
2. 阅读 [实际任务配置](task_config.yaml)。在当前环境可直接使用；迁移环境时更新路径、资源和执行说明。
3. 复制 [启动文本](agent_prompt.md) 的代码块，发送给当前工作区的 Agent。由 Agent 按配置完成冒烟、容量摸底、静态 decode 采样、报告生成和 golden 对照。

配置中的 `run_id: auto` 为每次执行创建新目录。实验结束保留本次服务。具体测量与判定规则见 [Step 1 执行说明](../../README.md)。本目录是人工发起的真实环境 testcase，不由 `test_report.py` 单元测试自动执行。

## 在哪里看产物

Agent 开始时会给出本次 `run_id` 和绝对路径：

- 运行目录：`/data00/kousaka/dp_comm_weight/check_logs/<run_id>/`。
- 回收目录：`/Users/bytedance/Desktop/2026D/monndaisyuu/certain_direction_research/gemma4_offline/tt_test/check_logs/<run_id>/`。

先看 `report/report.md` 和 `report/curves.png`，再查看 `report/gate.json`、原始 trace 与 `task_summary.md`。配置快照保存为 `task_config.input.yaml` 和 `task_config.resolved.yaml`。wrapper 在命令结束后回收更新文件，运行中的进度以远端日志为准。

## 已有结果与复现判定

[Golden 参考](golden/README.md) 已保存首次实测的 [报告](golden/report.md)、[曲线](golden/curves.png)、[验证说明](golden/validation.md) 及对应数据。核心预期是：当前已测范围的吞吐总体仍增长，Step 1 **不提前退出**，也不预测容量外收益。相同条件下这些结论应保持；报告文本和具体测量数值不要求完全相同。

本配置运行当前完整 SOP，预算内继续补足需要的重复，不要求逐条复刻首次验证的 9 轮试验。Agent 在本次 `task_summary.md` 中记录逐项 golden 对照及差异解释。首次静态独立重复不足等限制可被新实验改善；核心结论变化则需记录和排查，不能为匹配参考而改写结论。完整对照规则见 golden 说明。
