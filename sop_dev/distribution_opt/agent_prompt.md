# distribution_opt Agent 执行要求

阅读用户给定的任务 YAML、本目录 README，以及 `execution.instruction_files`。完成已选待通信 layer 数量的真实服务分布搜索，返回三套完整服务组 plan 和证据。

- 根据配置决定 direct/custom 执行入口；先检查 GPU/端口/进程归属、前置模型适配和带宽证据。可从已有文件推导的信息先核对，不重新要求用户提供已明确的参数。
- 用 `distribution_run.py prepare` 生成合法 plan、流量矩阵、首尾/窗口解释及输入哈希；说明固定单源能避免哪类源出口争抢，不宣称消除全部带宽竞争。
- 检查 `spacing_checks.json` 中相邻 fetch、同 buffer 的两步层间距及首尾触发位置。启用 `search.gap_repair` 时，对 `multi_uniform` 的意外相邻布局生成额外修正版：只改受影响 rank，保持首尾、每个 fetch 的 owner、层数、buffer 和源流量矩阵。保留原版及刻意成对的 `multi_pairs`；不能凭几何间距断言更快，也不能直接淘汰原版。没有合法修复或修复后重复时记录原因，不强行改 owner 或通信量。
- 用 `scan` 启动全部独立服务和 router，逐配置执行真实多模态请求及重复采样；每次必须核对实际 plan 生效、Event/DMA/coord_none/native Graph、raw IPC 和 KV 容量。不要单卡运行 SIDP，不添加跨服务运行时协调。
- 固定请求集合/压力/缓存起点/EOS。保持原始业务输入。请求只通过 router；健康、缓存、状态查询可直连成员。不要用客户端 concurrency 冒充实际 B，或用包含 prefill 的墙钟指标冒充 decode forward 吞吐。
- 检查每张卡的样本、batch/context/Graph 分布、前缀命中、KV 回退和运行错误。使用公共输入桶诊断同层数布局差异。没有足够证据时写明未分辨，不人为挑选有利样本。
- HTTP/CUDA/启动错误：记录证据并停止后续执行；连接不稳先查远端实际状态，允许有限重试。KV 回退是配置有效性问题，保留记录、从 top3 排除，其他正常 plan 可以继续测。
- 测完运行 `finalize_report.py --run-dir <run>` 固化分析版本并汇总差异；按公共 B/Graph/context 混合后的指标均值选择前三个完整 plan；公共覆盖不足不能用原始混合硬排前三。输出重复范围、归一化对照和限制，不拼接逐卡赢家、不宣称全局最优、不以必须有收益为结论目标。
- 交付 runtime `products/report.md`、`ranking.json`、图、`top3/`、原始证据位置、配置与实际命令、最终服务状态。新运行写新目录，golden 只读；仅在用户明确要求建立本轮参考时归档实际产物。
- 用户要求仅整理已有补充实验时，只归档并离线核对，不启动服务。不同批次使用各自的匹配样本与对照，不能把补充 A/B 的绝对吞吐塞进原排名；已有 best3 保持原交付，除非用户明确要求重新评选。本轮间距修复证据见 `tests/qwen2_5_vl_32b_wrapper/gap_repair/README.md`。

当前 adapter 实现 Qwen2.5-VL-32B BF16、8×TP1/DP1/PP1、counts=[4,6]。配置格式抽象不等于其他模型/拓扑已实现；能力不匹配时先扩展并验证适配器。
