# SIDP 评估、适配与吞吐优化：Agent 总入口

读取用户指定的总配置，顺序完成 `step1 → sidp_adaptation → info_collect → candiate_layers → distribution_opt → test_and_summary`。目标是在用户的模型、硬件和真实请求下判断 SIDP 是否值得使用，并交付最佳已测配置及证据；无收益也是有效结论。

用户启动模板：

```text
阅读 sidp/SIDP_SOP/sop_dev/entrance.md，完成 SIDP 评估、适配与吞吐优化相关工作。
总配置文件路径：<workflow.yaml 的路径>。
```

总配置格式见 [workflow.template.yaml](workflow.template.yaml)。本入口由 Agent 执行，不是新的脚本调度器；各步骤继续使用现有工具和配置格式。默认由同一个 Agent 完成整个流程。

## 1. 读取输入，确定工作目录

先读取总配置的 `inputs`，核对服务命令、真实测试命令及其引用脚本，确定模型、精度、部署拓扑、请求数据、生成参数和缓存策略。再读取 `execution_instructions`、`constraints` 及其中引用的说明；直接执行和 wrapper/SSH/容器执行均按本次输入处理，不从历史案例推断执行方式或可用资源。

- `inputs.workspace` 是 Agent 可访问的工程工作区，总配置中的相对文件路径以它为基准。运行环境不同于 Agent 环境时，工作目录、文件同步和产物回收由 `execution_instructions` 明确。
- `inputs.output_dir` 是本次 case 的工作目录。新 case 建议将总配置保存在 `<output_dir>/workflow.yaml`；若用户指定了其他位置，仍只更新用户指定的那一份，不另建第二份总配置。
- 每步工作目录为 `<output_dir>/<step名>/`。实际工具配置、plan、日志、数据、报告及临时脚本均写入该目录；允许按工具要求再分运行子目录。配置中的 `run_id`、`--run-dir`、`--out` 等须显式映射到这里。
- `sop_dev` 保存可复用的 prompt、工具、模板和固定 testcase。普通运行不往工程目录写产物，不修改模板或历史 `tests/golden/reference`。SIDP 适配所需源码修改仍进入工程，验证记录留在 case 目录；固化新 testcase 是单独的归档动作。

开始时告知总配置路径、case 工作目录、执行环境和本轮起始步骤。可从现有文件确定的参数自行读取；仅对阻碍执行且无法推导的信息请求补充。只管理本任务拥有的 GPU、端口和进程；先核对现有启动脚本是否包含清理其他服务的行为。

## 2. 按需阅读各步骤说明

进入某步时读取下表中的 README 和 prompt，再按它们的引用读取 skill、工具使用说明及配置模板。无需预先展开所有 testcase、日志和历史调查。

| 步骤 | 操作说明 | 回填总配置与推进条件 |
| --- | --- | --- |
| `step1` | [README](step1/README.md) · [prompt](step1/agent_prompt.md) | 填 `max_decode_batch_size`、`curve_path`、`decision`。`continue` 才进入适配；`stop` 结束收益探索。 |
| `sidp_adaptation` | [README](sidp_adaptation/README.md) · [prompt](sidp_adaptation/agent_prompt.md) | 填 `status` 和实际执行的 `ut_command`。多服务显存/KV 与输出正确性验收通过后写 `success`，再继续；失败写 `failed`。 |
| `info_collect` | [README](info_collect/README.md) · [prompt](info_collect/agent_prompt.md) | 填 `report_path`、`layer_weight_bytes`、`bandwidth_bytes_per_second`。信息和带宽证据完整、适用于本次环境后继续。 |
| `candiate_layers` | [README](candiate_layers/README.md) · [prompt](candiate_layers/agent_prompt.md) | 筛选完成后填 `offload_layer_counts`，不写分布。列表非空进入分布搜索；空列表结束本轮探索。 |
| `distribution_opt` | [README](distribution_opt/README.md) · [prompt](distribution_opt/agent_prompt.md) | 填最多三套完整服务组配置的 `plan_paths`，来自已完成的实测排名。非空才进入业务复核。 |
| `test_and_summary` | [README](test_and_summary/README.md) · [prompt](test_and_summary/agent_prompt.md) | 用保留的 plan 和用户真实业务脚本比较同资源 baseline，填最终 `report_path`。报告格式按本步文档执行。 |

单步文档中的“完成本阶段后停止”用于单独启动该步骤。通过本总入口执行时，正常完成后回填并继续；不必等用户逐步发起下一阶段。错误停止、证据不足、执行预算及用户限定的范围仍须遵守，不能用全流程目标绕过。

以下是阶段之间必须保持的边界，其余操作细节以各步文档为准：

- **Step1 只判断是否提前退出。** 确认当前真实负载的容量边界，观察当前容量内的 batch/decode 曲线；`continue` 不代表已证明更大 batch 或 SIDP 会有收益。客户端 concurrency 不写成实际 decode batch。
- **先适配，再做 SIDP 容量与性能实验。** 默认范围由适配文档定义为 FFN、独立服务关联、compute/DMA/Event/coord_none、fetch-plan 和原生 CUDA Graph。已有适配可核对复用，必须有匹配当前条件的多服务正确性和 KV 验收证据。性能测试的 `runtime_only` 不替代适配的输出一致性检查。
- **info_collect 不新启动推理服务测显存节省和 KV 增量。** 引用适配阶段已有记录，收集结构、约束及实测 DMA 带宽；容量随层数变化的实测交给 `candiate_layers`。需要空闲 GPU 测带宽时，先按归属停止本任务保留的服务。
- **层数与分布分开。** `candiate_layers` 使用真实服务实测容量、按带宽参考筛选数量；`distribution_opt` 只搜索已选数量的排布。通过 router 发请求，压力可调整；容量未确认或运行失败不算无收益，也不计入连续三次有效候补失败的早停。
- **分布结果必须进入真实业务复核。** decode 搜索的名次不能直接作为业务结论。最终报告区分 decode forward 指标与整批业务吞吐；沿用本次请求、生成和缓存规则，不以必须测到正收益为目标。

## 3. 生成各步骤的执行配置

总配置是用户输入与阶段结论的唯一共享记录。Agent 从它和已完成步骤的证据生成本步工具需要的配置，保存到本步工作目录；不要求用户再填写六份配置。模板字段与 CLI 参数的转换、路径解析按对应 README 处理，不能把总配置直接传给不支持它的脚本。

生成时重点处理以下交接：

- 适配使用本次 Step1 的配置快照和报告；整组 GPU 来自 `inputs.gpu_groups`，不从单卡 Step1 扩大推断。
- info_collect 从已完成步骤读取真实证据；报告应能找到逐层权重、owner/buffer、缓存和带宽等明细。总文件只摘录必要字节数和带场景、统计口径的带宽参考。
- 层数筛选读取本次信息采集报告中的带宽产品；分布搜索的层数严格来自 `candiate_layers.offload_layer_counts`。不能沿用模板中的 `[4, 6]`、旧延迟、旧报告路径或旧用户例外。
- 业务复核使用 `distribution_opt.plan_paths` 指定的确切文件，并核对所属排名、实验配置及实际生效布局。工具需要 `distribution_products/ranking.json` 时，从本次分布工作目录找到对应产物，不靠文件名排序或 glob 猜测。

现有部分工具只支持 Qwen2.5-VL BF16、8 个 TP1/DP1/PP1 服务，分布工具还固定了 `[4, 6]`，业务工具要求恰好三套 plan。总文件更通用不表示这些实现已经通用。若本次模型、拓扑、候补数量或 plan 数量超出工具范围，先按实际需求扩展并验证对应适配器；不能修改上游结论来迎合工具、补造或重复 plan。无法完成时保留证据并说明具体缺口。

新 case 的样本、预算、压力和验收范围由用户输入及本次阶段要求决定。模板或 testcase 中的历史值只作示例；同一比较内固定条件，不同阶段必要的压力调整记录在各自配置中。wrapper 场景须确认间接依赖和 plan 在运行环境实际生效，不能仅凭本地文件已修改判断部署成功。

## 4. 回填、续跑与结束

每步完成后，先保存配置、实际命令和证据，再更新总配置对应部分。总文件的字段口径见 [模板注释](workflow.template.yaml)；明细沿用本步已有报告，不再新增一套阶段交接文件。

- `null` 表示尚未得到可用结果，候补列表 `[]` 表示已完成但没有候补。运行结束、脚本返回 `stop` 或目录存在，都不自动代表该步完成；按本步报告中的完成条件判断。
- 继续前阅读上游结果指向的报告，以及对应工作目录中的未决项。尤其是 `capacity_unresolved`，不能因为已有部分候补就直接推进。用户明确允许暂定候补进入下一步时，在该步记录授权与适用范围，下游保留该限制，不把它改写为容量已证实。
- 续跑时读取已填结果并核对证据与当前输入是否匹配，从首个未完成或失效步骤继续。匹配的证据可以复用；输入或代码变化时只使受影响结果失效，恢复为 `null` 并保留旧证据，不重跑无关步骤。
- 实际运行目录按工具规则新建或安全续跑，不覆盖先前实验。连接中断先核对远端进程和进度，避免重复提交；重试和异常处理使用各步规则。
- 正常推进不逐步请求确认。若提前退出、预算耗尽或出现无法处理的阻碍，保存当前结果与本步原因，按配置收尾并报告；不将未执行的后续步骤填成完成。

结束时给出总配置和当前报告路径、完成到哪一步、结论及适用范围、必要的未决项和服务状态。全流程完成后，以 `test_and_summary.report_path` 作为最终交付入口，报告包含最佳已测 plan、与 baseline 的业务比较和逐 rank 分布展示；没有业务复核时，不能用早期估算宣称已获得最终收益。
