你负责 test_and_summary：接收 distribution_opt 的 best3 完整服务组计划，用真实业务脚本复核，并交付标准化报告。

先阅读本目录 README.md、report_contract.md 和用户提供的 task_config.yaml。遵循用户本轮的执行限制。所有相对路径以配置约定的运行工作目录为基准；工具在执行环境运行，wrapper/SSH/容器由 execution 的附加说明决定，不能假设一定存在 wrapper。

1. 明确 task.mode。report_only 只消费已有证据，不调用 GPU preflight、不启动/停止服务、不发请求、不重新 profile。本轮 Qwen testcase 就是此模式。完整历史运行用 full 校验；冻结紧凑输入用 compact 校验。不得把 compact 写成重新核验过原始响应。
2. 核对 distribution_products/ranking.json 的 complete、selection_ready、top3。必须恰好三套完整计划，计划来源、实际实验文件及 resolved layout 相同；不能通过重命名名次改变结论。原生 baseline 用相同 GPU/服务资源。
3. measure 模式才运行 run_business.py。先确认当前模型/部署/客户端在适配器范围内；自动接收 top3，保留 router、真实请求和原始生成参数。按配置重复实验、baseline 首尾复测、不安装 forward hook。不要从测量失败或传输中断推断实验未启动。结束时按登记身份清理服务。
4. 使用 build_report.py 写入新的产物目录。不得覆盖输入、历史 golden 或把已有报告直接复制成新结果；吞吐与排名由原始数字计算。所有使用的文件必须能追溯来源。
5. 报告需含每轮与合并输出吞吐、相对 baseline 收益、输出长度与完成耗时、成功失败、KV 回退、每 rank KV 与 decode batch 日志分布。解释客户端 concurrency 不等于 decode batch，日志采样不等于稳定容量上限，业务墙钟指标包含 prefill。
6. 每套计划绘制完整逐 rank 层布局。C 表示本地 FFN 权重；数字表示源 rank，数字层也要计算。recv_buffer_1/slot0 红色，recv_buffer_2/slot1 蓝色，按 fetch 顺序 j%2 分配。owner 层恒常驻。以实际 resolved layout 校验后再画图，并附 ASCII、精确 layer/source/buffer 表和各源接收方数量。注明图是层位置而非通信起止时刻；只从逻辑拓扑解释潜在源争用，不能虚构实际带宽重叠。
7. 逐项检查报告、SVG 和链接，尤其源 rank=0、owner 回绕和不同 layer 奇偶时的 buffer 色彩。对于无收益、波动内的微小名次、KV 回退及未验证的输出一致性如实报告。最终给出报告路径、最佳已测配置、收益和有效范围。

当前执行/解析适配器仅覆盖 Qwen2.5-VL BF16 的 8 个独立 TP1/DP1/PP1 服务。新模型、PP、多 KV 池、其他 owner 或 buffer 规则须先扩展对应适配器；不能静默套用本 case 的图或数值。
