# candiate_layers：实测容量并筛选待通信层数

输入是 Step1、SIDP 适配和 info_collect 的证据。输出是值得进入分布搜索的 layer 数量候补及其依据。保留目录名 `candiate_layers`。

本阶段保留 router 和真实请求脚本。带宽已经由 info_collect 测好；本阶段不重测带宽，不寻找最佳层号分布，也不把通信预算参考称为实际 SIDP 收益。

## 启动一个 Agent 任务

准备模型与真实数据、已适配的框架、info_collect 的 `bandwidth.json`、原生启动参数、测试脚本和空闲 GPU。填写 [配置模板](task_config.template.yaml)，将 [启动 prompt](agent_prompt.md) 中的配置路径替换即可。配置支持 Agent 直接在服务器执行，或由 `execution.extra_instructions` 指定 wrapper 等传输方式；工具本身不内置 SSH。

当前可执行 adapter 是 Qwen2.5-VL-32B BF16、八个独立 TP1/DP1/PP1 服务，见 [真实 testcase](tests/qwen2_5_vl_32b_wrapper/README.md)。其他模型/拓扑需适配 probe 与启动/容量解析，不能仅替换模型路径后使用 Qwen 的规则。

本次实测停在 6 层的容量回退问题，已保留 4 层，尚未完成整个候补域筛选。具体数据、停止原因和原始证据见 [运行记录](tests/qwen2_5_vl_32b_wrapper/run_notes.md)。

完成后先看 `check_logs/<run>/products/report.md` 和 `curves.svg`，再看 `candidates.json`。每个层数的原始证据位于 `<run>/nXX/`，原生基线位于 `<run>/baseline/`。wrapper 在命令结束后回收 `check_logs`；执行中的本地文件不是实时状态。

## Agent 的六步流程

1. **接收并核对。** 固定模型、实际启动参数、请求源、offset、生成参数/EOS、缓存与 Graph。核对带宽的 payload、raw IPC 代码、GPU 映射与相关版本。新实验使用新目录；旧的单服务 B=5 和修复前容量不直接作为本次整组基线。
2. **生成合法层数和初始分布。** Qwen 每 rank 64 层、8 个 owner 常驻；非零 fetch 数为 2、4、…、56。`balanced_owner_midpoint_v1` 在 owner 之间循环分配数量，再在该 owner 的层号中取均匀中点，各源逻辑出向量相同。它是容量测试种子，不声明最优分布。
3. **实测容量。** 先启动八个原生服务及 round_robin router，之后逐个层数重启整组 SIDP 服务。真实请求统一经过 router，仅调整请求数和 concurrency。先清空本组 cache，再运行不同压力；逐 rank 观测真实 decode batch、等待队列、KV 与 Graph，不按 concurrency 或 Graph padding 宣称 batch。
4. **逐点预算。** 使用实测 B(n)，分别记录每卡接收量 `n×W` 与结构净释放 `(n−2)×W`。原生 T 使用本次原生容量边界处的真实 decode forward Event 时间。单对卡实测参考用于乐观筛选，均衡互传参考另列敏感性数据。
5. **选择下一个点或停止。** 向上按偶数递增。所有服务的 `C/BW_ref >= T_origin` 后才累计失败；`Q_ref <= Q_origin` 累加，否则清零。连续三个有效候补失败，按经验早停；未测层数保留“未探索”标签。无效测量不算失败，先诊断/补测，不跳过缺口拼三连败。
6. **报告并交接。** 保留原始命令、trace、各服务 plan/KV、容量确认过程、公式、带宽来源、保留/筛除理由及停止原因。退出时停止本任务登记的服务，保留日志。下一阶段对保留层数搜索真实分布和吞吐。

## 当前容量判据与限制

探针通过原生 `--forward-hooks` 接入，仅在真实 decode 上抽样 Event；异步读取已完成 Event，不重复 forward，不修改模型计算，不增加运行期跨服务同步。Step1 的冻结状态重放不用于 SIDP。

每个候补按最终 KV 和之前实测 B 选择初始压力。这一步的估算只决定“发多少请求”，最终 B 完全由 trace 得到。每个候补的所有压力轮使用同一 request_count；不同候补可随容量扩大请求前缀，始终使用同一真实数据源和 offset，记录精确 count 与输入证据，保留原始生成和 EOS。这是工作负载相关的运行容量，不能推广到任意请求混合。

先丢弃预热 decode 步，再只在存在等待请求的样本中寻找有足够持续样本支持的最高 B。默认每 8 步抽样，边界至少 24 个样本；要观察到 KV 压力、原生 Graph、无回退请求和足够等待样本。KV 压力采用活跃占用或“可回收后空闲 KV 少于实际上下文长度”的佐证，不伪称精确读取了下一个请求的边际 admission 需求。

两个相邻、不同 concurrency 的成功压力轮必须覆盖全部 rank，且较低的 concurrency 也已超过边界所需供给。默认允许逐卡边界相差 1（`max_batch_variation: 1`），但两轮整组最高边界必须相同；设为 0 则要求逐卡严格一致。保留每卡实测区间，用上沿做乐观筛选，避免 router 请求组合变化造成一次较低 B 就过早淘汰。上沿不代表这些 B 曾在全组同时出现。原生 T 只取该卡实际处于所选 B 的轮次，不能搭配低 B 的较快 T。

所有 HTTP 请求须成功。超出上述区间或最高边界继续增长时补下一压力轮；配置预算内仍未确认，输出 `capacity_unresolved`，不写成无收益。请求失败、超时或服务错误停止当前实验并保留证据。

请求回退由探针在 `ScheduleBatch.retract_decode` 返回时独立累计并立即落盘，包含预热期与最后一次抽样之后的回退。原生监控中的 `num_retracted_reqs` 不是累计计数，不可直接作差使用。出现回退时，该轮不用于确认“无回退”的容量边界；请求最终成功不能替代这个判据。

最大实际 batch、batch 分位数、Graph 执行 B 和已确认的容量边界分别保存。`run_test.py` 的总耗时包含 prefill，不作为 decode 吞吐。SIDP 初始分布的实测 forward 耗时只作诊断，不能用它淘汰整个层数。

## 工具如何调用

[candidate_run.py](scripts/candidate_run.py) 由 Agent 在 GPU 环境调用，复用 [适配服务管理器](../sidp_adaptation/scripts/run_case.py)。新工具、probe、core、依赖脚本必须按配置同步；本地未同步的间接文件不会在远端生效。

```bash
SOP_DIR=sidp/SIDP_SOP/sop_dev/candiate_layers
CASE_CONFIG=$SOP_DIR/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
RUN_DIR=check_logs/qwen_candidate_layers_new
PYTHON=python3  # wrapper 场景在此替换为配置指定入口
COMMON=(--config "$CASE_CONFIG" --run-dir "$RUN_DIR"
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py
  --probe "$SOP_DIR/scripts/capacity_probe.py"
  --sync-files "$SOP_DIR/scripts/candidate_core.py" run_test.py)

"$PYTHON" "$SOP_DIR/scripts/candidate_run.py" prepare \
  --bandwidth sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/golden/bandwidth.json \
  "${COMMON[@]}"
"$PYTHON" "$SOP_DIR/scripts/candidate_run.py" scan "${COMMON[@]}"
```

`prepare` 固定配置、输入与源码指纹，确认模型和已有带宽记录可用于本机；不启动模型。`scan` 执行“原生基线 → 按层数 measure → 判定下一点”的循环，遇到三连败、合法域耗尽或测量问题返回。Agent 要监控进度、诊断异常和解释结论。

也可以逐点驱动：`measure --count 0` 测原生组，随后 `status` 返回下一层数，`measure --count N` 测该点。`report` 汇总已完成点。`stop` 只停止此运行目录登记且 PID 启动时间匹配的进程组，不使用全机 kill。不要并发操作同一个 run；运行中查看 `progress.json` 与日志，不再提交另一份 scan/measure。

prepare 后配置或工具/框架源码改变会拒绝继续，避免混合实验版本。已有成功点可以复用；中途留下未完成目录时先检查进程与日志，不覆盖证据或盲目重试。网络连接失败不等于远端任务失败；先确认 scan 是否仍在运行。

运行中可只读调用 `python3 scripts/inspect_run.py --run-dir check_logs/<run>`（脚本路径相对本目录；wrapper 使用其入口）。它展示进度、各卡 decode 样本和 KV，不改变测量与报告。

只有明确修改容量区间分析口径而测量条件不变时，新的 `prepare` 可追加 `--baseline-from check_logs/<prior_run>`，复用该实验刚完成的真实原生 trace。工具核对部署、请求、探针与框架源码、版本及其他容量阈值；保留旧分析、原始证据和导入来源，重新判定容量并按所选 B 配对 T。正常复现不需要此参数，应重新测原生基线。

## 正式产物

| 文件 | 含义 |
|---|---|
| `products/baseline.json` | 新测整组原生的各卡 B、T、KV 及来源轮次 |
| `products/candidates.json` | 每个有效/未确认点、候补列表、早停计数与未探索范围 |
| `products/candidates.csv` | 可直接检查的逐点表 |
| `products/evidence.json` | 输入和环境/源码指纹、各点容量证据入口 |
| `products/curves.svg` | 实测 B、纯通信时间参考、乐观吞吐及原生基线 |
| `products/report.md` | 结论、范围及限制 |
| `nXX/capacity.json`、`*.trial.json`、`probe_*/trace.*.jsonl` | 容量判据、实际请求命令、逐步证据 |
| `plans/`、`server_info.json`、worker/router 日志 | 期望/实际 plan、最终 KV、有效启动状态 |

tests 保存真实 Agent prompt、配置及实际执行后生成的参考证据。在线时延和 router 请求分配会波动，不做报告全文字节相等的承诺；固定输入的 plan/公式/三连败逻辑由单元测试和离线重放验证。不能把旧 golden 拷贝为本次实测结果，不能预填未测候补。

工具返回 `stop: true` 表示停止当前扫描，只有 `three_consecutive_reference_failures` 或 `legal_range_exhausted` 才完成筛选；`capacity_unresolved`/`baseline_not_confirmed` 必须报告为未完成。`archive_reference.py --run-dir <run> --output <新归档目录>` 可保留真实部分结果，但不允许覆盖 golden；`verify_reference.py --reference <归档目录>` 复核其固定摘要与判定。
