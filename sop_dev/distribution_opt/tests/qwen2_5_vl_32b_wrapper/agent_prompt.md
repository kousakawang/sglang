阅读 `sidp/SIDP_SOP/sop_dev/distribution_opt/agent_prompt.md`、同目录 README.md，以及 `sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/task_config.yaml`，完成本 case 的 4/6 层分布搜索。

使用 YAML 中指定的 wrapper 和真实多模态请求，在新的 check_logs 运行目录执行，输出前三个完整 plan、decode 数据/曲线与分布差异证据。golden 仅作参考，不覆盖；不要求获得正收益或相同的绝对性能数字。结束后停止本任务启动的服务。

当前 YAML 启用相邻 fetch 检查，保留 8 套基础候补并额外生成 n06_multi_gap_repaired。gap_repair/ 下的独立 A/B 归档用于解释该策略，不能混入新批次的排名。若用户仅要求离线核对新增实验，改用 gap_repair/agent_prompt.md，不运行服务。
