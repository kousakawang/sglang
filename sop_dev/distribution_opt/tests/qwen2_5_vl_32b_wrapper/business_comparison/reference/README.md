# 本次实测参考

实际运行目录：`check_logs/qwen_candidates_vs_baseline_v1`。本目录冻结报告、图、配置、计划、命令、每轮 summary/trial、源码及清理记录。原始响应 JSONL 和完整 worker/router 日志保存在上述运行目录（约 13 MiB），没有重复复制进这个紧凑参考。

`manifest.json` 校验本目录文件哈希；`trial.json` 内保留原始结果/客户端日志哈希。需要重新计算并核对原始证据时，应将 `report_comparison.py --run-dir` 指向完整运行目录，而不是本紧凑参考。

结论：原生 513.68 token/s；single_uniform 562.60（+9.52%）、multi_uniform 554.81（+8.01%）、single_tail 554.46（+7.94%）。这些是包含服务内 prefill 的请求阶段吞吐。三套本次均优于原生；微小布局排序并非长期结论。2,048 请求均成功，SIDP 无回退，baseline 两轮各一次回退。

复现使用上一级 prompt 和 task_config.yaml，输出到新的运行目录；不要求绝对吞吐或微小名次完全相同，不覆盖原有 distribution_opt golden。
