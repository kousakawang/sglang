# info_collect：为 SIDP 容量实验收集信息

本阶段位于 Step1 和 SIDP 适配之后，产出后续容量实验与层数/分布搜索需要的固定信息。**纯 DMA 带宽采集是本阶段必需项，决定待通信 layer 数量候补之前必须已有匹配目标环境的 `bandwidth.json`。** Qwen2.5-VL-32B 的实际用例见 [tests/qwen2_5_vl_32b_wrapper](tests/qwen2_5_vl_32b_wrapper/README.md)。

后续调查已将 Qwen 案例约 2.24 GiB/卡的结构节省与 KV 增量差额，主要归因到旧 SIDP 创建的额外 peer CUDA 上下文。见 [归因报告与最小实验](investigations/kv_gap/report.md)。现已改用接收卡 context 下的 raw IPC，三份 plan 均实测完整回收该容量；混合请求中的两处严格文本差异及受控重放一致的记录保留在 [修复与验收报告](investigations/kv_gap/fix/report.md)。按用户本轮要求继续补充 DMA 带宽前置信息；没有改写模型验收记录。

2026-09-17 新增八卡纯 DMA 实测，结果与方法已追加到 [Qwen 报告](tests/qwen2_5_vl_32b_wrapper/golden/report.md)。历史六个 JSON 及报告原正文仍代表修复前快照，不能当作当前容量；带宽附录用独立冻结输入、raw IPC 源码 hash 和渲染脚本记录。报告组合验证不代表在新框架上重跑了完整采集。后续候补采用实测 B(n)，方法见 [层数候补筛选](../../layer_count_candidate_screening.md)。

Agent 读取用户配置，复用已有实验观测，补采模型/权重、实际工作负载、通信约束、缓存与并发限制，并实测或核对复用 DMA 带宽，生成可核对来源的产物。信息就绪后进入“plan → 最终 KV → 实际稳定 batch”的容量实测。候补阶段只读取带宽产品；环境或执行路径改变时回到 info_collect 更新，不把第一次测速推迟到候补筛选。

总工作流的职责划分见 [Agent 总入口](../entrance.md)：本阶段不新启动推理服务来观测显存节省和 KV 增量，这项实测统一在 `candiate_layers` 完成。适配阶段已有 KV 验收记录可以作为历史证据引用；不为补充这些记录另跑服务。本阶段需要的 GPU 实验仅为独立 DMA 带宽采集或已有带宽证据的适用性核对。

## 用户准备什么、如何启动

准备模型目录、原始请求文件、当前使用的代码、Step1 与适配报告/原始记录，以及执行环境说明。模型精度、拓扑、owner、Graph 等条件必须与已完成实验一致。新测带宽还需要目标 GPU 的空闲窗口；若已有匹配记录，可直接复用。无需加载模型或发送推理请求，probe 不操作现有服务生命周期。

1. 填写 [配置模板](task_config.template.yaml)，包括必填的 `bandwidth` 部分。Qwen 历史重放可使用 [实际 YAML](tests/qwen2_5_vl_32b_wrapper/task_config.yaml)。
2. 将 [启动 prompt](agent_prompt.md) 中配置路径替换后交给 Agent。
3. 完成后查看 `check_logs/<新运行目录>/products/report.md`，再检查 `candidate_context.json`、`bandwidth.json` 和对应明细文件。wrapper 执行时，等命令结束后回收同名目录；以配置中的产物根目录为准。

`execution.mode=direct` 表示 Agent 已在模型/数据所在环境，直接用配置的 Python 命令。`custom` 表示先读附加说明，再通过 wrapper 或其他入口执行；工具本身不内置 SSH/container 逻辑。相对的 `inputs.observations`、`bandwidth.observations`、`validation.golden_directory` 以配置文件所在目录为基准，模型/数据/代码路径以运行工作区为基准。YAML 由 Agent 编排执行；当前 `collect.py` 只消费原结构/容量字段，不会自动启动 probe。

## Agent 的工作

1. **核对继承条件。** Step1 决策只表示不提前退出，适配 ready 只表示已验证相应模型/拓扑/plan；继承真实覆盖范围。比对代码、模型、精度、缓存、Graph 和请求集合，条件不匹配时明确报错。
2. **固定可复用观测。** 保存原始 Step1 曲线、容量边界、适配的每卡最终 KV、实际布局、Graph 和请求覆盖，以及原始响应 usage。记录来源 hash，不重跑 benchmark 来制造相同数字。
3. **读取当前固定信息。** 权重 tensor/shape/dtype/bytes、打包规则、owner/slot/合法 plan、模型缓存结构、request 和 Graph 档位、物理 GPU 及互联。每项区分直接观测、代码推导、历史实测和估算。
4. **生成计划相关统计。** 分别记录释放的参数字节、新增 buffer、接收量和各源出向流量。固定 plan 下按稳态摊销 tail，独立服务出向流量依赖接收方 forward 速率。结构节省量和实测 KV 增量分别保留。
5. **采集必需的带宽信息。** 在目标 DMA/IPC/Graph 路径上测代表 payload，或验证已有原始记录可用于本任务，按下一节生成 `bandwidth.json` 和报告章节。不使用标称链路速率填充实测字段。
6. **交付、比较并停止。** 检查全部八个正式产品，尤其带宽、payload、环境和通信路径是否匹配；缺失或不匹配就列为未完成，不能宣告 info_collect 就绪。输出目录保持独立；有 golden 时严格比较整个 products 目录。失败时说明原因，不能覆盖 golden、使用容差或复制 golden 成为新结果。本阶段不跑容量压力测试、布局搜索或新的推理请求。

全量逐层计算计时、与模型 compute 同跑时的带宽竞争和完整 allocator 归因不是本阶段必需项。它们留给后续实际 forward 实验；不能因此省略本阶段的纯 DMA 标定。任何未观测项保持明确的 unknown，不填 0。

## 必需的带宽采集

`bandwidth.required` 固定为 true，Agent 按 `mode` 选择执行方式：

| mode | Agent 动作 | 可以用于当前候补筛选吗 |
|---|---|---|
| `measure` | 在目标空闲 GPU 上运行匹配的 probe，冻结原始结果并生成产品 | 核对模型 payload、硬件与执行路径后可以 |
| `reuse` | 读取已有原始结果，核对 GPU 型号/映射/拓扑、相关软件和 DMA/IPC 代码版本、payload 组件、slots 与 Graph 模式 | 匹配后可以；不匹配时重新采集或记录未完成 |
| `frozen_replay` | 历史 testcase 从冻结输入确定性重放，检查完整性与 hash，不重新测速 | 仅说明历史证据重放成功；不能自动视为与当前运行环境匹配 |

至少覆盖单对卡单向、双向以及目标服务组的均衡互传与单源多接收方争用；按实际卡数选择适用场景，两卡时合并等价场景。payload 使用模型真实搬运组件的尺寸，区分单层与连续多层，记录预热、重复采样、每接收端 Event 时间、同一窗口整组带宽和数据校验。每份 payload 只计一次，带宽产品统一使用 bytes/s，报告展示十进制 GB/s。

当前 [probe_dma_bandwidth.py](scripts/probe_dma_bandwidth.py) 实现八卡 Qwen2.5-VL BF16 TP1/PP1，包含 63 场景。`probe_script`、`probe_args`、`warmup`、`repeats` 由 Agent 转成明确命令；其他模型/拓扑要选择或适配对应 probe，不能只改模型路径套用结果。下面是当前八卡案例的新测示例，先完成结构信息采集，在同一个运行目录补充带宽：

只想单独测试 owner 轮换 AllGather，可用 [独立脚本与说明](../../../benchmarks/README.md)。它用 `--size` 控制每卡贡献大小，保留完整 allgather 结果，不需要模型或 SGLang；其 JSON 属于独立 benchmark，不替代这里要求的完整 63 场景带宽产品。

```bash
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/probe_dma_bandwidth.py \
  --model-config /data00/models/Qwen2.5-VL-32B-Instruct/config.json \
  --warmup 3 --repeats 9 --layer-copies 16 \
  --out check_logs/info_collect_new/dma_probe.json
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/render_dma_bandwidth_report.py \
  --probe check_logs/info_collect_new/dma_probe.json \
  --summary check_logs/info_collect_new/products/bandwidth.json \
  --report check_logs/info_collect_new/products/report.md
```

direct 模式在服务器运行；wrapper 模式的结构采集和 GPU probe 都在远端执行，probe 显式传入脚本和模型配置参数，回收原始 JSON 后在本地汇总带宽。复用模式将 `--probe` 替换为配置指定的原始记录。汇总工具只依赖标准库，校验原始时间/字节与统计值、完整场景和数据正确性，不操作 GPU。新测工具遇到 GPU 被占用会退出，不主动停止服务。

完成条件是原始结果完整、数据校验通过、环境适用性已核对，且 `bandwidth.json` 和报告已生成。产品保存全部场景、参考值、原始结果 hash 与 probe/后端源码指纹；这些是纯 DMA 经验参考，不宣称物理带宽上界，也不判断最优分布。后续候补表必须引用本产品及选用的场景，不只抄一个无来源的带宽数。

## 产物契约

| 文件 | 内容与证据口径 |
|---|---|
| `candidate_context.json` | 模型、拓扑、执行规则、缓存/请求/Graph 限制、继承的 Step1 数据及未知项 |
| `weight_inventory.json` | 每层真实 checkpoint tensor 元数据、映射后的 FFN tensor、结构可释放量、DMA payload；说明运行时布局推导的适用条件 |
| `plan_inventory.json` | baseline 和代表 plan 的逐 rank owner/resident/fetch/slot、源接收矩阵、结构节省、历史实测 KV 与差额 |
| `workload.json` | 原始生成参数、样本指纹、实际多模态展开后的 token 使用量；不把逻辑 tokens 当作前缀复用后的边际 KV |
| `capacity_estimates.json` | 固定总上下文、无前缀共享的 KV-only batch 预算，及 Graph padding；全部标记需要实测 |
| `bandwidth.json` | 必需的纯 DMA 实测：payload、环境/路径、各场景逐 rank 与整组统计、经验参考、原始数据与工具 hash；不包含模型计算竞争 |
| `provenance.json` | 观测输入、模型配置/header、数据、采集器、规则代码和依赖版本指纹 |
| `report.md` | 确定性生成的人可读报告；正文对应容量等 JSON，带宽章节对应 `bandwidth.json`；混合历史证据必须标明不同版本 |

正式产物全部位于 `products/`，统一排序、UTF-8、LF，不引入每次重放的运行目录、时间、随机 ID、当前空闲显存或进程状态；可以引用冻结观测的固定日期、来源和校验结果。`runtime_checks.json` 是可选旁路运行记录，单独保存，不参与模型信息的 golden 比较。不会把业务字段从 products 中排除或只比较几个核心结论。

## 当前工具与边界

[collect.py](scripts/collect.py) 是 Qwen2.5-VL-32B BF16、8×TP1/DP1/PP1 的已实现 adapter，提供三个命令：

```bash
# 一次性从已完成实验中归档观测，输出目录选择新的位置。
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/collect.py freeze-inputs \
  --step1-run check_logs/qwen_step1_v1 \
  --adaptation-run check_logs/qwen_sidp_adaptation_v1 \
  --out check_logs/info_collect_inputs_new/observations.json

# 在有模型、数据、依赖和 nvidia-smi 的运行环境执行。
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/collect.py collect \
  --config /path/to/task_config.yaml --out check_logs/info_collect_new

# 完成上面的必需带宽步骤后再比较全部八个产品。
# compare 只依赖 Python 标准库，可以在回收产物后本地执行。
python3 sidp/SIDP_SOP/sop_dev/info_collect/scripts/collect.py compare \
  --actual check_logs/info_collect_new/products --golden /path/to/testcase/golden
```

`freeze-inputs` 固定已测结果，`collect` 从模型和数据重新读取结构并计算结构/容量统计；它输出的七文件只是本阶段的一部分，单独运行成功不代表 info_collect 已完成。Agent 必须再用带宽工具补齐 `bandwidth.json` 并更新报告，之后才可交付。`compare` 对目录文件集合和每个字节严格比较；缺文件、多文件和内容变化都返回非零退出码。普通 testcase 复现使用已归档的 `inputs/observations.json` 与 `bandwidth.observations`，无需重新 freeze 或测速。

当前 adapter 读取实际 safetensors headers，按已核对并固定 hash 的未量化 TP1 loader 推导 gate/up 融合布局；没有加载全部权重、读取运行进程 tensor 或重新测量历史 KV。变换规则与实际适配输出一致，但不宣称提供所有量化模型通用的 storage/alias 导出。模型、规则或依赖版本变化会拒绝沿用旧观测，需要重新核对并形成新案例。

模板描述任务输入；其他模型/精度/拓扑需要 Agent 使用对应 adapter，不能仅修改 model path 就沿用当前公式。本阶段不会修改正在运行的服务或框架。
