# Qwen2.5-VL-32B：8 个独立服务的 SIDP 适配 testcase

入口为 [实际配置](task_config.yaml) 与 [启动 prompt](agent_prompt.md)。本案例使用 8 张 H20、8 个 TP1/DP1/PP1 服务、原生 BF16，SIDP 固定 compute + DMA + Event、无协调、原生 decode CUDA Graph。这里的测试不会证明所有 PP 组合已经通过。

2026-09-16 已完成实测：baseline 与 A/B/C 共 64 次请求成功；三个 SIDP plan 的 48 个输出均与对应 baseline 完全一致。每卡 KV 容量从 50,227 增至约 60,500（8 层）或 86,400（16 层）。详见 [golden 报告](golden/report.md) 与 [核心验收结论](golden/README.md)。

## 实验内容

基线关闭 SIDP，仍启动同样 8 个独立服务。A/B/C 则启动完整 SIDP 组，owner 恒常驻；所有部署使用相同的 `sglang-router round_robin`。

| 配置 | 每个 member 待通信 FFN 层数 | 分布 |
|---|---:|---|
| baseline | 0 | 原生完整权重，不启用 SIDP |
| plan_a_spread8 | 8 | 在合法非 owner 层中分散选择 |
| plan_b_tail8 | 8 | 选择尾部合法非 owner 层 |
| plan_c_spread16 | 16 | 在合法非 owner 层中分散选择 |

所有方案保持 `mem_fraction_static=0.8`、Graph 最大 B=128。使用原始视频 JSONL 的前 16 条请求，分两波，每波 8 条、并发 8；保留原始 `temperature=0`、`max_completion_tokens=2048` 和 EOS。分波属于客户端压力配置，各 SIDP 服务仍独立调度；本案例不增加任何运行期投票/统一机制。

A/B 验证同层数异分布，A/C 验证不同层数的 KV 增量；各方案均与 baseline 逐请求比较 message 和 finish_reason，并记录耗时。运行日志记录实际 owner/resident/fetch 清单、Graph decode 和各成员成功处理的 router 请求。

这些是功能验收 plan，不是已优化分布。当前 A 的 rank 1–7 都从 owner 0 取所选的 8 层，存在源端集中；后续搜索应同时考虑 owner 流量。验收记录该布局下的实际耗时，不把它当作模型适配后的最优性能。

## 代码接入点

- [Qwen2DecoderLayer](../../../../../../sglang/python/sglang/srt/models/qwen2.py)：补充全局 layer ID 与 SIDP 绑定字段；stage 首尾调用 begin/end，FFN 前等待 ready，FFN 后记录 consume 并推进预取。保持 attention、视觉与原生 residual 路径。
- [ModelRunner](../../../../../../sglang/python/sglang/srt/model_executor/model_runner.py)：允许 Qwen2.5-VL 使用已有 SIDP 初始化；首版限定未量化权重、标准 Qwen2 decoder、compute + DMA + Event、无协调，拒绝 dummy compute。
- [SidpManager](../../../../../../sglang/python/sglang/srt/layers/sidp/sidp_manager.py)：复用既有 owner、fetch-plan、权重释放、Event 与 Graph 路径；增加 debug 模式下实际层分布的初始化日志用于验收。

PP 的 stage 首尾沿用 manager 的实际层段绑定；本 testcase 的 GPU 验收范围为 8×DP1，PP 不标记为已实测。后续 batch 容量探索仍应验证新的实际工作点，不能把 capture 最大 B=128 当作已经实测到该并发。

## Agent 执行方式

准备好模型目录、原始视频 JSONL、媒体缓存、已安装的 SGLang/sglang-router 和可用的 GPU/端口；路径及启动参数集中在配置中。先检查配置中的 GPU/端口归属，复制启动 prompt 即可。工具 [run_case.py](../../scripts/run_case.py) 接受本案例 YAML 的 `case_runtime` 扩展字段，可分别启动、测试、收集状态、停止和汇总。脚本在 GPU 环境执行；当前通过配置继承的 wrapper 调用。

wrapper 要显式同步 runner、配置、引用的 Step 1 配置与 `run_test.py`；框架修改由已配置的 `FORCE_SYNC_FORWARD_DIRS=sglang` 同步。`run_jsonl_chat_batch.py`、数据和媒体缓存沿用容器版本。Agent 应核对实际版本和代码 hash。

手动复现时在工作区根目录运行以下流程，修改 `RUN_DIR` 为未使用的目录。若已有本任务服务占用 GPU/端口，先核对归属并停止；runner 不会按端口清理未知服务。

```bash
set -e
PYTHON=(/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python)
RUNNER=sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py
CASE=sidp/SIDP_SOP/sop_dev/sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
SOURCE=sidp/SIDP_SOP/sop_dev/step1/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
RUN_DIR=check_logs/qwen_sidp_adaptation_repro_new

for VARIANT in baseline plan_a_spread8 plan_b_tail8 plan_c_spread16; do
  "${PYTHON[@]}" "$RUNNER" launch --config "$CASE" --run-dir "$RUN_DIR" --variant "$VARIANT" --sync-files "$SOURCE" run_test.py
  "${PYTHON[@]}" "$RUNNER" trial --config "$CASE" --run-dir "$RUN_DIR" --variant "$VARIANT" --sync-files "$SOURCE" run_test.py
  if [ "$VARIANT" != plan_c_spread16 ]; then
    "${PYTHON[@]}" "$RUNNER" stop --config "$CASE" --run-dir "$RUN_DIR" --sync-files "$SOURCE"
  fi
done
"${PYTHON[@]}" "$RUNNER" report --config "$CASE" --run-dir "$RUN_DIR" --sync-files "$SOURCE"
```

直接在远端运行时使用 `PYTHON=(python3)`，并确保配置与依赖已存在。`--sync-files` 只是 wrapper 传文件的显式参数，直接执行时可省略。复用的配置不是将 Step 1 的单服务试验继续运行。

## 产物与恢复

原始产物写入运行环境 `check_logs/<run_id>/`，wrapper 每次命令完成后回收同一路径到 Agent 工作区。先看 `report.md`、`evaluation_readiness.json`；各部署目录保存完整命令、服务/router 日志、原始响应和 KV 容量，`plans/` 保存实际 plan。

本次运行目录为工作区 `check_logs/qwen_sidp_adaptation_v1/`；容器内为 `/data00/kousaka/dp_comm_weight/check_logs/qwen_sidp_adaptation_v1/`。报告、结构化验收结果、版本信息和 plan 另存一份在 [golden/](golden/README.md)。复现要重新实测并与本轮 baseline 对比，golden 用于检查核心结论，不要求耗时和绝对 KV 数值完全相同。

网络中断后先检查远端 `active_processes.json`、`<variant>/launch.json`、`<variant>/trial.json` 及进程状态，避免重复提交。runner 拒绝覆盖同名已启动的 variant 或已提交 trial；失败重测使用新的运行目录并保留失败证据。`stop` 只停止该运行记录且进程启动时间仍匹配的进程组。

默认结束保留最后一组服务；如需结束，使用相同 `RUN_DIR` 调用 `stop`。端到端耗时包含 prefill、调度与排空，不把它标成纯 decode 性能，也不在这里判断最优分布。
