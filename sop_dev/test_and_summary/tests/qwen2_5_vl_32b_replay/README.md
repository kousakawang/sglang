# Qwen2.5-VL-32B：不访问 GPU 的真实业务报告 testcase

将 [agent_prompt.md](agent_prompt.md) 交给 Agent，并提供 [task_config.yaml](task_config.yaml)。这是历史真实实验的报告重放，不是新压测，也不是静态手写报告。

`inputs/business_evidence` 来自 `check_logs/qwen_candidates_vs_baseline_v1`：先用本阶段工具的 full 模式核对原始请求、日志、计划和服务，再导出约数百 KB 的紧凑证据包。包内 manifest 覆盖所有消费文件；原始响应 JSONL 与完整 worker 日志未复制，compact 重放不声称重新校验它们。原始完整运行中的输入 token 总量、256 请求/concurrency=128、8 个独立服务和运行参数均保留在冻结配置/每轮记录里。

`inputs/distribution_products` 原样保存 distribution_opt 的 ranking.json 和前三套 plan。它的顺序是 decode 排名；最终业务排名由本阶段重新计算。所有输入只读，历史 distribution_opt golden/reference 均不改写。

在工作区根目录执行：

```bash
python3 sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/build_report.py \
  --evidence-dir sidp/SIDP_SOP/sop_dev/test_and_summary/tests/qwen2_5_vl_32b_replay/inputs/business_evidence \
  --distribution-products sidp/SIDP_SOP/sop_dev/test_and_summary/tests/qwen2_5_vl_32b_replay/inputs/distribution_products \
  --evidence-level compact \
  --out-dir check_logs/qwen_test_and_summary_replay
```

输出目录须不存在；重放时使用新名字。查看 `report.md`、`figures/layout_*.svg`、`summary.json` 和 `layouts.json`。SVG 每个 rank 都有 64 个位置，C 是本地 FFN、数字是源 rank；每卡 6 个数字，按 fetch 次序红/蓝交替，分别表示两个接收 buffer。所有位置仍计算。

参考产物在 [golden/report.md](golden/report.md)。当前生成器不写时间戳或输出绝对路径，同一输入与代码的 compact 重放可逐文件比较；Agent 的自然语言解释无需逐字相同。核心结果：baseline 513.68、single_uniform 562.60（+9.52%）、multi_uniform 554.81（+8.01%）、single_tail 554.46（+7.94%）token/s，2048 次请求成功；SIDP 无回退，baseline 两轮共两次回退。微小布局排名不作长期结论。
