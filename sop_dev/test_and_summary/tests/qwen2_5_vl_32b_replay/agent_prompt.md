阅读 `sidp/SIDP_SOP/sop_dev/test_and_summary/README.md`、`agent_prompt.md`、`report_contract.md`，以及本 testcase 的 `task_config.yaml`，完成 Qwen2.5-VL-32B 的 test_and_summary 离线报告重放。

只读取本 testcase 的 inputs，不重新测试，也不使用 wrapper 或访问 GPU。按配置调用 build_report.py，在新的输出目录生成标准报告、逐 rank 源 rank/红蓝 recv buffer 图、结构化指标和计划。核对输入 manifest、best3 与实际布局；与 golden 比较。报告应保留 baseline 513.68 token/s、最佳 n06_single_uniform 562.60 token/s（+9.52%）的核心结论，准确说明 compact 验证边界。不能直接复制 golden 作为产物。

最终提供报告和布局图路径，说明本轮只重算历史数据；不要覆盖 golden 或历史原始实验目录。
