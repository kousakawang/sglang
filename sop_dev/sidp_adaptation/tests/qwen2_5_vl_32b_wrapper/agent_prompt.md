# Qwen2.5-VL-32B SIDP 适配与复现任务

在当前工作区的 Agent 会话中发送：

```text
请读取任务配置：
/Users/bytedance/Desktop/2026D/monndaisyuu/certain_direction_research/gemma4_offline/tt_test/sidp/SIDP_SOP/sop_dev/sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
以及当前工作区下：
sidp/SIDP_SOP/sop_dev/sidp_adaptation/README.md
sidp/SIDP_SOP/sop_dev/sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/README.md
检查 Qwen2.5-VL-32B 的 FFN SIDP 适配，已有正确实现则复用；缺失时完成适配。
按配置实际启动完整 8 服务组，完成三类端到端验收，保存新的运行目录及可复现证据。
交付输出和耗时对比、逐卡 KV cache 增量及 evaluation_readiness；完成适配验证后停止。
参考 testcase 的 golden/README.md 核对核心结论，不能用历史结果代替本轮实测。服务收尾按配置执行。
```

运行环境变化时先更新配置中的路径和资源，产物不覆盖历史运行。
