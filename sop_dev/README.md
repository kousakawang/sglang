# SIDP 收益评估 SOP：执行入口与当前结果

当前已用 Qwen2.5-VL-32B-Instruct BF16、8×H20、8 个独立 TP1/DP1/PP1 服务跑通首轮流程：判断原生 decode 曲线是否饱和 → 适配 → 收集信息 → 筛选层数 → 搜索分布 → 真实业务比较。服务经 router 接收真实多模态请求，SIDP 使用 FFN、compute + DMA + Event、coord_none 和原生 CUDA Graph。

完整流程由 [entrance.md](entrance.md) 驱动同一个 Agent 执行，各阶段保留独立的 prompt、YAML、工具及 testcase。[agent_workflow.md](../agent_workflow.md) 中的 Model-X 和 `sop.*` 接口仍是历史设计示例，不能当作真实实验数据或现成命令。

## 启动完整流程

复制 [workflow.template.yaml](workflow.template.yaml) 到本次 case 工作目录，命名为 `workflow.yaml`，填写 `inputs`。然后发送：

```text
阅读 sidp/SIDP_SOP/sop_dev/entrance.md，完成 SIDP 评估、适配与吞吐优化相关工作。
总配置文件路径：<workflow.yaml 的路径>。
```

Agent 不在工程根目录时，将入口路径换成可访问的路径。查看用户指定的 `workflow.yaml` 获取各步结果入口；详细配置、日志与报告在 `inputs.output_dir/<step名>/`，最终报告由 `test_and_summary.report_path` 指向。续跑使用同一入口和总配置，Agent 核对并复用已完成证据。

## 总文件格式

[workflow.template.yaml](workflow.template.yaml) 是整个任务唯一的共享记录：用户填写 `inputs`，Agent 完成一步后回填对应结果。模型、精度、部署参数和数据从命令及其引用脚本读取，不重复抄写；默认直接执行，wrapper 等方式作为附加说明。

字段口径见模板注释，目录分离、执行顺序、回填和续跑约定统一放在 [entrance.md](entrance.md)。各 step CLI 仍使用自己的配置格式，由 Agent 在 case 目录生成执行配置，不直接加载总文件。工程里的固定 testcase/golden 不随新任务自动更新。

当前层数列表约定每个 rank 相同，PP 时每个 stage 都使用该数量；不同 stage 独立选数量时再扩展字段。层大小不一致时，后续须读取逐层字节数，不能假设相同层数必然有相同释放量。

## 按阶段启动 Agent

| 阶段 | Agent 要解决的问题 | 执行说明与配置入口 |
| --- | --- | --- |
| step1 | 当前容量内增大 decode batch 是否已无收益，是否提前退出？不预测容量之外的收益。 | [README](step1/README.md) · [真实 testcase](step1/tests/qwen2_5_vl_32b_wrapper/README.md) |
| sidp_adaptation | 目标模型能否用所需 SIDP 组合正确执行，并支持可变 fetch-plan？ | [README](sidp_adaptation/README.md) · [真实 testcase](sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/README.md) |
| info_collect | 获取模型、权重、KV、owner/buffer 约束及目标路径实测带宽。 | [README](info_collect/README.md) · [真实 testcase](info_collect/tests/qwen2_5_vl_32b_wrapper/README.md) |
| candiate_layers | 实测不同释放量对应的 batch，用通信预算筛选层数候补。 | [README](candiate_layers/README.md) · [真实 testcase](candiate_layers/tests/qwen2_5_vl_32b_wrapper/README.md) |
| distribution_opt | 对合法完整服务组 plan 实测分布影响，保留前三。 | [README](distribution_opt/README.md) · [真实 testcase](distribution_opt/tests/qwen2_5_vl_32b_wrapper/README.md) |
| test_and_summary | 接收 best3，用真实业务脚本比较 baseline，交付标准报告及逐 rank 通信层/源/buffer 图。 | [README](test_and_summary/README.md) · [启动 prompt](test_and_summary/agent_prompt.md) · [真实离线 testcase](test_and_summary/tests/qwen2_5_vl_32b_replay/README.md) |

用户先准备可用的服务启动命令、真实请求脚本与数据、模型路径、GPU/部署拓扑和执行方式。使用总文件时由 Agent 从 `inputs` 整理各阶段工具配置；单独执行某一阶段也可直接使用其现有 YAML。Agent 阅读对应 README、agent_prompt.md 和任务配置；已有匹配证据可以继承，不因进入下一阶段而重复全部实验。

直接在 GPU 环境运行使用 `execution.mode: direct`；wrapper/SSH/容器入口以配置中的附加说明提供。当前工具适配器有模型/拓扑限制，换环境须先核对各阶段 README，不能只替换模型名称。新运行使用新的产物目录；testcase 的 golden/reference 保留作历史参考。

## 本次已得到的结论

- **原生阶段**：当前负载的 batch 边界为 B=5，未满足吞吐饱和提前退出条件。
- **显存回收**：旧 torch IPC 相关路径造成的额外 peer CUDA context 占用已修复，使用接收卡 context 下的 raw IPC。[修复实测](info_collect/investigations/kv_gap/fix/report.md)
- **层数阶段**：4 层通过筛选；6 层在该阶段容量证据仍不足，按用户确认作为暂定候补进入实测。后续测到收益不回写为当时已完成容量证明。[原始筛选报告](candiate_layers/tests/qwen2_5_vl_32b_wrapper/golden/report.md)
- **分布阶段**：搜索 4/6 层的固定单源、多源均衡、尾部和成对分布，保留三套 6 层 plan。匹配后的 decode forward 吞吐较原生约提升 15.3%–16.1%；这是 forward 指标。[分布结果](distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products/analysis.md)
- **业务阶段**：256 条真实多模态请求、concurrency=128，每轮清空 radix cache 后自然命中；三套 SIDP 均测到正收益。没有 forward 采样 hook，指标包含 prefill、排队、调度和收尾。[业务报告](distribution_opt/tests/qwen2_5_vl_32b_wrapper/business_comparison/reference/report.md)

业务阶段已独立为 [test_and_summary](test_and_summary/README.md)。本轮仅利用上述已有数据重建 [标准报告及布局图](test_and_summary/tests/qwen2_5_vl_32b_replay/golden/report.md)，增加每个 rank 的 C/源 rank 字符串和红蓝双 buffer 展示，没有重新测量。

| 配置 | 平均整批耗时（秒） | 合并输出 token/s | 相对原生 |
| --- | ---: | ---: | ---: |
| 原生 8 服务 | 366.97 | 513.68 | — |
| n06_single_uniform | 334.67 | 562.60 | +9.52% |
| n06_multi_uniform | 339.18 | 554.81 | +8.01% |
| n06_single_tail | 339.23 | 554.46 | +7.94% |

本轮业务最高配置是 [n06_single_uniform 完整 8-rank plan](distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products/top3/2_n06_single_uniform.json)。文件名的 `2_` 是上一阶段 decode 搜索名次，业务复核没有重命名历史产物。每卡 fetch 6 层、固定向 `(rank+1)%8` 的 owner 拉取，层号近均匀分布。

原生 KV 容量 50,227 token/卡，三套 6 层方案都是 63,187 token/卡。业务测试共 2,048 次请求全部成功；SIDP 无 KV 回退，baseline 两轮各一次。输出验收范围为 runtime_only，未在本轮证明逐 token 一致。

当前应交付“在这套模型、显存参数、输入和部署下测到收益，以及最佳已测 plan”。三套布局之间最高/最低吞吐只差约 1.47%，前后 baseline 自身差约 2.31%，不据此确定长期名次，也不宣称全局最优。是否扩大独立重复或换业务负载属于后续实验，不是本轮遗漏的已执行结果。

## DMA 路径核查如何接回主线

独立 allgather 的 node trace 已由用户在远端采集并提供解析报告：Graph 内 784 条 P2P memcpy，0 条 kernel。该证据确认所测 raw IPC + CUDA memcpy + Graph 搬运路径未使用 SM 通信 kernel。[用户提供的 node 结果与来源边界](../../benchmarks/tests/results/nsys_trace_nodes_user_report.md) · [独立脚本、解析及复现方式](../../benchmarks/README.md)

这项核查支撑通信实现路径；它不是一次完整 SGLang 服务 trace，也不替代模型计算与 DMA 并行时的真实 forward 测试。主线仍以实测回答：释放的显存能否增加有效 batch，以及 batch 收益能否覆盖通信和资源竞争导致的延迟增长。现有业务比较已经完成该 Qwen case 的首轮验证。
