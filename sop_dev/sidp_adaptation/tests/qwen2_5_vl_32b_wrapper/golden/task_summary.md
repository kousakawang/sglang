# Qwen2.5-VL-32B-Instruct SIDP 适配交付

2026-09-16，运行 `qwen_sidp_adaptation_v1`。适配及三类端到端验收通过，详见 [实测报告](report.md) 与 [evaluation_readiness.json](evaluation_readiness.json)。本阶段完成后停止收益搜索，最后一组服务按配置保留。

## 实现与代码检查

SGLang develop 基于 `8f275f995e`，本轮修改三个框架文件：

| 文件 | 改动与检查 |
|---|---|
| `sglang/python/sglang/srt/models/qwen2.py` | `Qwen2DecoderLayer` 保存全局 layer ID，增加 SIDP 绑定字段。在 FFN 前 wait ready，FFN 后 record consumed 并推进预取；stage 首尾调用 begin/end。没有修改 attention、视觉 encoder、norm、residual 和 FFN 算子。关闭 SIDP 时走原执行路径，本轮整组 native baseline 已执行。 |
| `sglang/python/sglang/srt/model_executor/model_runner.py` | `maybe_init_sidp` 允许 Qwen2.5-VL；检查实际 decoder 类型，并限制未量化 FFN、compute + DMA + Event、coord_none、非 dummy compute。沿用 load_model 之后、KV 分配和原生 Graph capture 之前的 SIDP 初始化顺序。 |
| `sglang/python/sglang/srt/layers/sidp/sidp_manager.py` | 仅增加 debug 下实际 owner/resident/fetch 布局日志。复用原有权重发现、IPC、双缓冲、释放与 Graph 生命周期；未改基础通信协议。 |

Qwen2 MLP 的共享参数为 `gate_up_proj.weight` 与 `down_proj.weight`，没有 FFN bias。两者由现有 `_get_ffn_params` 发现，远端层参数重新绑定到接收 buffer，原 storage 释放后交给现有 KV 容量初始化处理。

每个服务独立启动；所有 SIDP 成员完成初始化 rendezvous/IPC 信息交换和 owner 发布后，建立接收 buffer，随后使用原生 CUDA Graph capture。运行期间按 fetch 层的计算顺序从固定 owner pull，Event 维护 ready/consume 依赖；`end_forward` 沿用通信流 join，包含下一次 forward 的 cycle0 尾部预取。不开启动态协调、device barrier 或 host 投票。

PP 段首尾绑定及 `(L−stage_start)%G` owner 规则做了代码检查；本次 GPU 验收只有 PP1，不将 PP2 或其他拓扑标记为已实测。基础内部机制未新增细粒度测试矩阵。

## 实测条件与结果

- 8 张 H20（每卡约 95.6 GiB），8 个 TP1/DP1/PP1 独立服务，BF16，`mem_fraction_static=0.8`，原生 Graph capture 最大 B=128。
- 原始视频 JSONL 的前 16 条请求，保留 temperature=0、max_completion_tokens=2048 和 EOS。每波 8 条、并发 8，共两波；各服务仍独立调度。使用相同 round_robin router，开始正式测试前各 worker flush cache，视觉 cache 关闭。
- baseline、A=8 层分散、B=8 层尾部、C=16 层分散，共 64 次请求成功。三个 SIDP plan 的 48 个完整 message/finish_reason 与对应 baseline 完全一致，每轮每个成员实际处理 2 条正式请求。
- 最终每卡 KV token：baseline 50,227；A 60,495–60,511；B 60,495；C 86,415–86,431。所有卡均有净增量，C 大于 A。实际解析布局与 plan 一致，owner 常驻。
- 总耗时分别为 82.901 / 224.922 / 137.598 / 293.960 秒。每轮实际 decode batch 均为 1，Graph decode 为 True。未看到 OOM、CUDA 运行错误、请求失败或输出差异。

这些耗时包含真实请求的多模态 prefill、调度和排空，不能作为纯 decode 吞吐。当前三份 plan 用于功能验收；A 的 rank 1–7 均从 owner 0 拉取所选 8 层，存在源端集中。此次所有 SIDP plan 都更慢，尚未证明吞吐收益；下一步仍需实测 KV 增量可支持的 batch，再进行真实 forward 下的分布搜索。本轮没有验证更大实际 batch 或 PP，不能由 capture 的最大 B 推出这些工作点已经通过。

## 执行、生效与复现

工具为工作区 `sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py`，完整配置与启动 prompt 在 `tests/qwen2_5_vl_32b_wrapper/`。该工具提供 launch/trial/snapshot/stop/report；每个变体目录的 `launch.json`、`trial.json` 保存实际命令。`plans/` 保存对应 plan，`worker_*.log` 保存实际布局、Graph 和 router 覆盖证据，`wave_*.results.jsonl` 保存原始响应。

本次通过 `/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python` 在容器 `/data00/kousaka/dp_comm_weight` 执行。显式同步 runner、配置、引用的 Step 1 配置及 `run_test.py`；框架由 wrapper 已配置的 `FORCE_SYNC_FORWARD_DIRS=sglang` 同步。没有修改 `run_jsonl_chat_batch.py`，沿用远端版本、远端模型与媒体缓存。

[environment.json](environment.json) 记录远端三个框架文件的 SHA256，已与本地修改逐一核对一致。[verification_environment.json](verification_environment.json) 记录请求入口、原始输入前 16 行和模型配置 hash；软件版本为 torch 2.11.0+cu130、sglang 0.5.17、sglang-router 0.3.2、transformers 5.12.1。框架文件与 runner 的 Python 语法检查、SGLang diff whitespace 检查通过，复现命令的 Bash 语法及文档链接检查通过。

一次只读连接检查因 SSH/rsync 中断，按用户允许重试后恢复，没有重复提交 trial。原 Step1 服务停止后的初次启动检查遇到端口 TIME_WAIT，runner 改用 SO_REUSEADDR 探测后正常启动；当时尚未启动新服务，也没有通过按端口杀进程解决。

## 最终服务状态

报告生成时，`plan_c_spread16` 的 8 个服务及 router 仍运行：GPU 0–7，worker HTTP 8100–8107，router `http://127.0.0.1:8080`，SIDP rendezvous 29500。之前的 baseline/A/B 已通过本次记录的 PID 与进程启动时间核对后停止。

这份 golden 中的存活状态是当时快照。后续任务先检查当前资源与进程归属。停止本次服务使用相同 `--run-dir check_logs/qwen_sidp_adaptation_v1` 调用 runner 的 `stop`，不要使用旧 Step1 的 PID 文件。
