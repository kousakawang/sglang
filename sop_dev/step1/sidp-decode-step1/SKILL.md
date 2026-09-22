---
name: sidp-decode-step1
description: 执行 SIDP 收益评估的原生 decode Step 0/1，用真实请求测容量、固定状态完整 forward 曲线并判断是否提前退出。
---

使用用户可运行的服务入口和真实请求脚本，产出当前容量内的 batch/decode 曲线。不预测容量外收益，不做 SIDP 模型适配。

## 读取与核对任务

先读用户指定的任务 YAML、[执行说明](../README.md)，以及配置中的 `execution.instruction_files`。配置格式见 [模板](../task_config.template.yaml)。配置是 Agent 的输入，probe/report 没有 `--config` 参数，由你转换为实际工具调用。

1. 检查 `schema_version: 1`、必填项、未填占位符及参数一致性。根据已有文件核对可推导信息；仍缺少的执行信息再向用户确认。检查正数预算、初始并发不超过上限，以及 `business` 模式下的检查标准。
2. 区分 Agent 与运行环境。`direct` 时直接在 `runtime_workdir` 执行，即使该目录本身位于远端服务器；`custom` 时读取执行附加说明，确定命令转换、环境变量、文件传输和状态检查方法。没有足够的执行说明就不能假定存在 wrapper。路径和 URL 按 README 的环境规则解析。
3. 核对原生命令实际使用的模型、GPU、TP/DP/PP、SIDP、显存与 Graph 设置。配置中的描述不等于实际设置，发现不一致先解决，不静默改写命令。只调整 `workload.allowed_changes` 允许的请求参数；不改变 prompt、媒体、EOS、生成参数或精度。
4. 检查工具适配能力。当前 launcher 依赖 `build_cmd` / `main`，trial 使用当前 `run_test.py` 的 argv；`controls` 不会自动生成适配器。静态重放仅验证 Qwen2.5-VL、TP1/DP1/PP1、普通 full-attention。其他入口需核对接口，其他状态模型需验证重放语义，不能绕过能力检查。
5. 生成未使用的 run ID，给出运行和交付目录的绝对路径。保存 `task_config.input.yaml` 原始配置、`task_config.resolved.yaml` 解析后的配置，并持续在 `task_summary.md` 记录实际命令与状态。这些文件由 Agent 写入，工具不会自动生成。自定义执行还需按配置收集文件。

当前 wrapper 示例只同步显式文件参数及配置目录，probe、launcher、test-script 必须按说明传入；间接 import/调用的本地文件不一定生效。这是该执行入口的限制，直接执行无须套用。原框架不需要文件修改，probe 经已有 `--forward-hooks` 挂载，仅影响本次进程。

## 执行实验

1. **冒烟**：复现原生命令并确认真实多模态推理完成。HTTP/运行错误、OOM、无有效 token 是问题；`runtime_only` 不以 JSON 格式或业务准确率阻断性能测试，`business` 按配置额外检查。冒烟失败先停止后续性能实验，交付错误证据。
2. **动态容量**：同配置重启采集服务，先按 `initial_concurrencies` 粗扫，再细化边界，在边界附近达到 `capacity_repeats` 的独立压力重复。客户端 C 不等于实际 B。看活跃 KV、可回收缓存、队列和下一个真实请求大小；KV 没到 100% 也可能容不下下一请求。使用相同请求集合/缓存策略做重复验证。请求量须高于并发，并检查实际供给；只达到配置中的并发上限不代表确认原生容量。
3. **静态采样**：从真实服务取有效 decode 状态，测量窗口内暂停调度，固定 B、KV、MRoPE 重复完整 forward。按 `static` 配置传入 `--sample-every`、`--windows-per-batch`、`--replays`，先校验 logits 等价。记录全部 context lengths、实际 B、Graph padding B、运行路径。该 phase 的 HTTP 时间受插桩扰动，不作为端到端吞吐。重放等价性不能因忽略业务质量而跳过。
4. **汇总与 gate**：用 `step1_report.py` 汇总和画图，将上下文桶与两项 gate 阈值映射为 `--context-bucket`、`--minimum-gain`、`--max-cv`。容量确认须引用真实 trial 和运行证据。正式饱和判断需要可比上下文、动态/静态计时对照与独立 trial；窗口内重复 forward 不能冒充独立实验。当前工具最低要求每点 3 个独立 trial / 9 个窗口，配置不能降低；若用户要求更多，补足后才能采用提前退出结论。若原始 `gate.json` 与更严格的配置要求不同，在 `task_summary.md` 明确最终判断及未满足项，保留原始工具输出。

全程遵守 `max_concurrency`、`max_requests_per_trial`、`max_trials`，为 capacity 和 static 的重复预留预算；单 trial 传入 `--trial-timeout`。连接错误按 `connection_retries` 有限重试，执行状态不明先查 health、trial 文件和进程，不盲目重启或重复提交。预算耗尽时汇总已有数据并说明不足，不自动扩大预算或降低门槛。

只管理 `owned_service_description` 中已核实属于本实验的服务；示例 launcher 会清理目标端口，先确认归属。结束按 `lifecycle.on_finish` 保留或停止，并核对停止命令的作用范围。

## 交付与边界

交付配置快照和实际命令、原始 trace、容量及曲线数据、PNG/SVG、gate、限制说明和服务状态，按 `artifacts` 配置提供可访问的链接。说明稳定区间和覆盖的请求集合；未测区域留空。未完成完整采样时不能把冒烟结果当成完整 Step 1。

只观察到增长或没有足够证据时，不提前退出，也不宣称扩大 B 或 SIDP 必然有收益。模型仅能容下少数请求时，保留真实稀疏曲线，不缩短上下文补点。默认 5% 是可调整的工程门槛；Step 1 只判断当前容量内是否已经饱和，完成后停止，不预测容量外收益或进入 SIDP 适配。
