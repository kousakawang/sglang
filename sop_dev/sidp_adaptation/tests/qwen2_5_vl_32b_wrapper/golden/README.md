# Qwen2.5-VL SIDP 适配 golden

本目录保存本次真实远端运行 `qwen_sidp_adaptation_v1` 的报告与结构化证据快照。它是可供 Agent 对照的验收参考，不要求报告措辞、绝对 token 容量或耗时逐字相同。

先阅读 [报告](report.md)、[代码检查与运行说明](task_summary.md) 和 [结构化验收结果](evaluation_readiness.json)。`plans/` 保存实际使用的三个 plan；`environment.json` 保存框架文件 SHA256，`verification_environment.json` 保存软件版本、模型配置及请求入口/输入选择 hash。完整服务、router、客户端日志和原始响应保存在工作区 `check_logs/qwen_sidp_adaptation_v1/`，本目录不重复复制这些大文件。

复现应保持以下核心结论：

1. 基线和每个 SIDP plan 均启动完整 8 服务组，原始 16 条多模态请求成功完成，router 实际覆盖全部成员。
2. A/B 各成员 fetch 数均为 8，但层分布不同；C 为 16。运行时解析清单匹配 plan，owner 始终常驻。
3. 所有 SIDP 响应的完整 message 和 finish_reason 与本轮 baseline 一致，不检查业务 JSON 答案质量。
4. 使用 compute + DMA + Event、coord_none，真实 decode 使用原生 CUDA Graph。
5. 每卡最终 KV token 容量相对 baseline 为正增量，且 C 大于 A。不要将 Graph capture 上限误认为真实请求 batch。

本次只实测 8×TP1/DP1/PP1，真实 decode batch 为 1。PP、更大 batch、量化权重及更广泛的 plan 分布未由这些结果验证。后续环境改变导致输出差异时，应首先在新环境内重新建立 baseline；不能直接以跨版本字符串差异判定 SIDP 错误。

耗时是观测值，不设“与 golden 相同”或“必须优于 baseline”的门槛。本次 plan 不是性能最优分布，A 存在 owner 源端集中；这些数据不证明 SIDP 有吞吐收益。后续扩大 batch 和分布搜索另行开展。
