# Qwen2.5-VL info_collect Agent testcase

[配置 YAML](task_config.yaml) 和 [Agent 启动文本](agent_prompt.md) 是复现入口。当前模型为 Qwen2.5-VL-32B-Instruct BF16，8 张 H20，8 个独立 TP1/DP1/PP1 服务的已验证 SIDP 场景。

## 输入与 golden

- `inputs/observations.json`：从已完成的 Step1 和适配实验归档的真实观测，包含来源文件 hash、曲线、每卡最终 KV、实际 plan/Graph 和 16 条请求 usage。它不包含本阶段计算得到的每层字节、流量矩阵或容量预算答案。
- 运行环境中的模型 safetensors、JSONL、SGLang 代码、软件依赖和硬件：每次重新读取。模型只读配置和 shard header，不占用新的模型显存，不读取/保存原始请求正文到产品。
- `inputs/dma_bandwidth_probe.json`：2026-09-17 在同一机器、修复后的 raw IPC 路径上新增的 63 场景纯 DMA 实测原始结果；与修复前的容量观测分别记录版本。
- `golden/`：8 个正式产品，包括 [报告](golden/report.md) 和必需的 [bandwidth.json](golden/bandwidth.json)。原六个 JSON 和报告原正文保留历史快照；带宽产品与报告章节从冻结 DMA 输入确定性生成。比对覆盖全部文件和字节，没有忽略字段或数值容差。

这里固定历史性能/容量观测作为输入，不重新运行 benchmark。重新压测的时间和 KV 容量可能波动，那属于更新上游观测的另一个任务；不得悄悄替换输入后要求本 testcase 仍然通过。当前进程状态通过单独的 `runtime_checks.json` 记录，不是正式产品。原始归档目录为 `check_logs/qwen_step1_v1` 和 `check_logs/qwen_sidp_adaptation_v1`；有随附 inputs 后，复现不要求这些原始大日志仍存在。

追加调查已确认约 2.24 GiB/卡差额的主要原因是额外 peer CUDA 上下文，见 [归因报告](../../investigations/kv_gap/report.md)。[生产修复](../../investigations/kv_gap/fix/report.md) 已实测回收这部分 KV 容量；该报告保留了混合请求严格文本比较的两处差异及受控重放一致的记录。本 testcase 的容量 JSON 仍是修复前历史采集快照，保留当时的未归因字段；本次带宽补充不更新容量或模型正确性状态。当前框架 hash 已变化，本历史采集应拒绝直接沿用到新代码，不能声称重新完成了全套信息采集。

## 执行

用户准备好 YAML 中的模型/数据路径、对应修改后的 SGLang 代码和软件环境，复制启动文本即可。本 testcase 的 `bandwidth.mode=frozen_replay`，按原始记录重放带宽产品，因此不需要空闲 GPU 或再次测速。现有服务可以保持运行，采集不会操作服务生命周期。若模型、代码或依赖与归档容量观测不匹配，Agent 应明确报错并说明，不能套用旧数字。冻结带宽重放通过也不意味着整组混合版本证据可直接用于当前任务。

手动复现时从工作区根目录执行，`RUN_DIR` 使用未使用的新目录：

```bash
set -e
PYTHON=(/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python)
ROOT=sidp/SIDP_SOP/sop_dev/info_collect
CASE=$ROOT/tests/qwen2_5_vl_32b_wrapper
RUN_DIR=check_logs/qwen_info_collect_repro_new
"${PYTHON[@]}" "$ROOT/scripts/collect.py" collect \
  --config "$CASE/task_config.yaml" --out "$RUN_DIR" \
  --sync-files "$CASE/inputs/observations.json"
python3 "$ROOT/scripts/render_dma_bandwidth_report.py" \
  --probe "$CASE/inputs/dma_bandwidth_probe.json" \
  --summary "$RUN_DIR/products/bandwidth.json" \
  --report "$RUN_DIR/products/report.md" --historical-capacity
python3 "$ROOT/scripts/collect.py" compare \
  --actual "$RUN_DIR/products" --golden "$CASE/golden"
```

以上完整采集命令要求与历史观测匹配的模型和框架快照；当前修复后的代码会在第一步被 hash 检查拒绝，不能跳过检查。wrapper 显式同步脚本、YAML、观测文件，已配置的 `FORCE_SYNC_FORWARD_DIRS=sglang` 同步框架。通过 `ONLY_SYNC_BACK_DIRS=check_logs` 回收生成结果。报告补充和 compare 在回收后本地执行，不需要 GPU。直接在服务器执行时改为 `PYTHON=(python3)`，确保全部输入已存在；无需 wrapper 时可以省略 `--sync-files`。

`compare` 应输出 `equal: true`、`compared_files: 8`、`differences: []`，返回 0。缺少 `bandwidth.json` 必须失败；不能只比较旧七文件。任何字段/字节、文件缺失或意外新增均失败，返回 1。产生差异后先看 provenance，确认是否换了模型/输入/代码/硬件；不要自动重写 golden。

## 检查产物

历史正式产物来自 `check_logs/qwen_info_collect_v2/products/`，第二次独立采集为 `check_logs/qwen_info_collect_v3/products/`。当时全部 7 个文件逐字节一致，见 [validation.json](validation.json)；其中报告 hash 是追加带宽章节之前的值。初次追加带宽报告时，使用该归档正文和冻结 DMA 输入组合生成，见 [bandwidth_validation.json](bandwidth_validation.json)。该历史验证仅是报告组合和七文件比较，不是新框架上的重新采集，也不是重新测得容量。

以上两份 validation 保留各自历史版本。将带宽正式纳入 info_collect 后，当前八产品重放与缺文件/损坏输入检查见 [bandwidth_stage_validation.json](bandwidth_stage_validation.json)。新增工具只汇总已有真实 DMA 原始记录，没有重新测 GPU 或新容量，也没有绕过旧采集器的框架 hash 检查。

先看 `check_logs/<run>/products/report.md`，再看 `candidate_context.json` 和 `bandwidth.json`。后者的 `references` 给出候补筛选参考，`scenarios` 保留全部 63 场景的每卡与整组数据，`provenance` 指向原始 JSON 和代码 hash；速度统一为 bytes/s。所有产品均在本地同名运行目录回收；容器内路径为 `/data00/kousaka/dp_comm_weight/check_logs/<run>/products/`。

仅核对本次新增的必需带宽产品时，不依赖历史容量代码，可在本地运行：

```bash
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/render_dma_bandwidth_report.py \
  --probe sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/inputs/dma_bandwidth_probe.json \
  --summary check_logs/qwen_bandwidth_replay_new/products/bandwidth.json
```

该文件应与 `golden/bandwidth.json` 逐字节一致。它是带宽步骤的独立重放，不是完整 info_collect 的成功证明。

关键事实包括每层 FFN 实际字节、KV 每 token 字节、每 rank fetch/slot/owner、接收与源出向流量，以及结构净节省和实际 KV 增量的区别。容量估算包含明确假设与 Graph padding，不能当作 SIDP 稳定 batch 测量。

复现完只报告结果，不继续加压、修改启动配置或搜索分布。Step1 的实际 B=5 与适配验收 B=1 是不同实验范围；本用例保留两者及原始证据。

## 新任务的必需 DMA 实测（不是 golden 重放）

脚本为 [probe_dma_bandwidth.py](../../scripts/probe_dma_bandwidth.py)，当前 adapter 限定八卡、Qwen2.5-VL BF16 TP1/PP1 的 FFN payload。需要八卡空闲以及已修复的 `sglang/srt/layers/sidp/cuda_memcpy.py`；脚本检查现有 GPU 进程，发现服务仍在运行即退出，不主动杀服务。实测使用了 raw IPC 修复后的版本，精确 hash 在冻结 JSON 和报告中。

```bash
/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python \
  sidp/SIDP_SOP/sop_dev/info_collect/scripts/probe_dma_bandwidth.py \
  --out check_logs/qwen_dma_bandwidth_new/probe.json
```

直接在远端执行时，将 wrapper 换成 `python3`。默认模型配置为 `/data00/models/Qwen2.5-VL-32B-Instruct/config.json`，可用 `--model-config` 显式指定，payload 由配置尺寸推导；本 demo 不读取权重内容。默认每 replay 搬 16 层，3 次预热、9 次采样，另含 1/8 层和轮转 14 层场景。63 场景包括 56 有向单独卡对、双向、四组独立卡对、环形、单源七接收方、均衡多源。

查看新的 `probe.json` 中的 `completed`、各场景 `correct`、原始时间、软件/源码 hash、前后 GPU 进程状态。结果会波动；正常 testcase 重放只读取随附冻结 JSON 生成附录，不重测带宽来追求相同字节。新实测不要自动覆盖已归档输入或 golden。容量扫描和最优分布搜索是下一阶段工作，方法见 [层数候补筛选](../../../../layer_count_candidate_screening.md)。

新任务将 `bandwidth.mode` 改为 `measure` 并使用新的运行目录；生成 `products/bandwidth.json` 与报告章节后，这一项才算完成。已有匹配实测可选 `reuse`，按 info_collect README 核对当前环境。不能把带宽缺项留到候补阶段补做。
