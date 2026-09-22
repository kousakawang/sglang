# Step 1：原生 decode 容量与性能曲线

输入是用户可运行的启动入口和真实请求脚本。输出是当前可运行范围内的容量数据、batch/decode 曲线与提前退出判断。当前实现适配 Qwen2.5-VL-32B、单卡 TP1/DP1/PP1；不启用 SIDP。

## 用户如何发起一次 Step 1 任务

用户填写一份任务配置，再把简短的启动 prompt 交给 Agent。Agent 负责核对执行环境、启动服务、选择压力点、采集数据和生成报告；后面的命令章节用于查看具体执行方式，也可以用于手动复现。

**复现当前任务**：使用 [Qwen2.5-VL-32B testcase](tests/qwen2_5_vl_32b_wrapper/README.md)，其中已保存 [实际配置 YAML](tests/qwen2_5_vl_32b_wrapper/task_config.yaml) 和 [可直接发送的启动文本](tests/qwen2_5_vl_32b_wrapper/agent_prompt.md)。在当前环境不需要重新填写模板；每次执行生成新的 run ID。

### 1. 准备并填写配置

复制 [任务配置模板](task_config.template.yaml)，例如保存为 `sidp/SIDP_SOP/sop_dev/step1/task_config.yaml`，填写所有 `<...>`。也可以复制已填好的案例，只修改与本次环境不同的内容：

- [直接执行示例](examples/qwen2_5_vl.direct.yaml)：Agent 已在目标服务器或容器内，可以直接运行 Python。
- [wrapper 执行示例](examples/qwen2_5_vl.wrapper.yaml)：Agent 在当前本地工作区，通过已有 Python wrapper 在远端容器执行。

两份示例使用相同的模型、原生启动命令和实验参数；差别仅在执行路径与产物回收说明。示例中的 GPU、端口归属和绝对路径需要按实际环境核对。

| 配置块 | 用户提供或核对的内容 |
|---|---|
| `task` | 实验名称；`run_id: auto` 让 Agent 生成未使用的运行 ID |
| `execution` | Agent 与运行环境的工作目录、运行环境内的 Python 命令；特殊执行方式的附加说明 |
| `model` / `resources` | 模型路径、GPU、TP/DP/PP、SIDP 状态，以及可以重启的服务范围 |
| `service` | 已验证可运行的原生启动命令、必要环境变量、访问地址；可选停止命令 |
| `workload` | 真实测试命令、数据与媒体条件、压力参数接口、可调整项、业务质量检查要求 |
| `experiment` | 并发和请求预算、重复与采样要求、超时、重试及判定门槛；模板提供默认值 |
| `artifacts` / `lifecycle` | 运行与交付目录、必要的回收方式；结束保留还是停止本次服务 |

模型、数据、媒体缓存和被间接调用的依赖必须在**运行环境**可用。报告绘图环境需有 `matplotlib`，由 Agent 在执行前检查。保持用户真实输入、生成参数、EOS、精度和原生显存配置；`runtime_only` 允许忽略业务输出质量，但仍检查运行成功和重放等价性。

### 配置如何描述执行环境

`execution.mode: direct` 表示 Agent 已能直接在运行环境执行命令，包括 Agent 本身就在远端服务器的情况。`custom` 表示需要额外执行方式，通过 `extra_instructions` 或 `instruction_files` 告诉 Agent 如何执行、传递环境变量、同步文件及读取运行状态；可用于 wrapper、SSH 或其他已有入口。wrapper 不是必选依赖。

`service.launch_command`、`workload.test_command` 和 `execution.python_command` 始终描述**运行环境内的原生命令**。wrapper 前缀、路径映射等只写在附加说明中。例如两份案例的启动命令都是 `python3 start_server_sidp.py`，wrapper 示例另外说明如何转换为实际调用。

路径与地址按以下规则解释：

- `agent_workdir`、`runtime_workdir` 填各自环境内的绝对路径。原生命令中的相对脚本、模型和数据路径以 `runtime_workdir` 为基准。
- 配置文件和 `instruction_files` 必须能被 Agent 读取；相对的补充文件路径以配置文件所在目录为基准。
- `runtime_root` 相对 `runtime_workdir`，`agent_root` 相对 `agent_workdir`；都追加本次 `run_id`。直接执行时通常指向同一个目录；不同时需说明如何收集产物。
- `base_url` / `health_url` 从运行环境访问；其中的 `localhost` 不表示 Agent 所在电脑。

这是 **Agent 读取的任务规格**，现有 probe/report CLI 没有 `--config` 参数。Agent 负责把配置转换为实际调用，记录原始配置、解析后的配置和最终命令。模型/资源字段用于核对启动命令实际生效的参数，不会自动改写启动脚本；二者不一致时先查明原因，不静默切换配置。

当前工具适配本仓库的 `start_server_sidp.py` / `run_test.py` 和上述 Qwen 模型。配置格式可描述其他命令，但不会自动增加工具的适配能力：launcher 目前依赖 `build_cmd` / `main` 接口，trial 目前使用示例中的压力参数名。`controls` 填写不同接口或 `null` 时，Agent 先检查如何适配；其他模型或并行方式也必须验证采集与重放支持，不能绕过能力检查。

实验总 trial 数、最大并发/请求数和连接重试次数由 Agent 管理。单 trial 超时和静态采样设置转换为 probe 参数；`context_bucket_tokens`、`minimum_gain`、`max_trial_cv` 分别传给 report 的 `--context-bucket`、`--minimum-gain`、`--max-cv`。当前 report 的最低重复要求固定为每点 3 个独立 trial / 9 个窗口，配置不能降低；提高要求时，Agent 补足后才能采纳提前退出结论。预算不足以确认容量或满足采样要求时，如实报告证据不足。

### 2. 启动任务

在能访问工作区和配置文件的 Agent 会话中，发送 [启动 prompt](agent_prompt.md)。只需替换配置路径，不必在 prompt 中重复模型、命令和预算：

```text
请读取任务配置 <填写配置文件路径>，以及
sidp/SIDP_SOP/sop_dev/step1/README.md 和
sidp/SIDP_SOP/sop_dev/step1/sidp-decode-step1/SKILL.md，
按配置执行 SIDP SOP Step 0/1，产出当前容量内的 batch-size / decode 数据、曲线和提前退出判断。
开始时告知 run_id 和产物位置，结束时给出报告链接及服务状态；完成 Step 1 后停止。
```

这种方式不需要把 skill 安装到全局目录，也不需要先手动启动采集服务。Agent 不在工作区根目录时，将 prompt 中的文档路径换成可访问的路径。需要手动复现时，从下方“1. 复现与冒烟”开始，按自己的配置选择执行入口。

### 3. 查看进度和产物

Agent 在开始时给出解析后的绝对路径：运行产物在 `artifacts.runtime_root/<run_id>/`，面向 Agent 的交付产物在 `artifacts.agent_root/<run_id>/`，相对根目录按前述规则解析。默认是对应工作区下的 `check_logs/<run_id>/`。

直接执行且目录相同时可直接查看运行文件。自定义执行按 `collection_instructions` 收集；当前 wrapper 示例在每次命令结束后回收更新文件，**不是实时同步**。trial 运行中以运行环境的日志为准；连接中断先核对实际 trial 状态，避免重复提交。

| 想检查什么 | 在本次运行目录下查看 | 如何理解 |
|---|---|---|
| 这次任务的输入和实际调用 | `task_config.input.yaml`、`task_config.resolved.yaml`、`task_summary.md` | 由 Agent 保存；summary 记录实际命令、完成情况、配置要求是否满足及最终服务状态 |
| 服务是否启动、实际配置和 OOM/运行错误 | `server.log`；冒烟阶段为 `smoke_server.log` | 应看到服务就绪、最终 KV 容量和实际执行参数 |
| 当前试验命令、状态和请求结果 | `<trial>.trial.json`、`<trial>.client.log`、`<trial>.results.jsonl`、`<trial>.results.summary.json` | `returncode` 在试验结束后写入；HTTP 成功率和端到端吞吐不等于纯 decode 性能 |
| 每步实际 batch、上下文、KV、队列和计时 | `trace.<pid>.jsonl`、`<trial>.loads.jsonl` | trace 是逐步记录；loads 是轮询快照 |
| 容量边界的判断依据 | `capacity_evidence.json`（确认边界后由 Agent 编写） | 应引用实际 trial，说明适用负载、限制原因及未验证范围 |
| 最终结论与曲线 | **`report/report.md`、`report/curves.png`**；可导出 `report/curves.svg` | 先看这两个文件，再检查数据和判定依据 |
| 可复用的数值数据 | `report/curve.json/.csv`、`report/capacity.json/.csv`、`report/calibration.json/.csv` | 分别是静态曲线、动态容量和动态/静态耗时对照 |
| 是否提前退出 | `report/gate.json` | `early_exit` 表示满足当前观测下的退出规则；`do_not_early_exit` 不表示已证明 SIDP 有收益；同时查看 `observation` 和 `reason` |

完整任务应交付曲线及对应数据、容量证据或未确认原因、gate 判断和服务状态。若只完成冒烟或工具执行中断，不能把缺少性能采样的结果当作完整 Step 1 报告；预算耗尽或证据不足则应明确写在报告中。

本 README 末尾的 `results/qwen2_5_vl_32b/` 是**已有验证案例的快照**，不会随新任务自动更新。检查新任务时，以 Agent 给出的 `check_logs/<run_id>/report/` 为准。

## 文件与执行位置

- `task_config.template.yaml`：用户填写的标准任务配置。
- `examples/qwen2_5_vl.direct.yaml` / `examples/qwen2_5_vl.wrapper.yaml`：直接执行与 wrapper 执行示例。
- `agent_prompt.md`：驱动 Agent 的启动 prompt。
- `sidp-decode-step1/SKILL.md`：实验流程和判定约束。
- `sidp-decode-step1/scripts/step1_probe.py`：启动时挂载采集、执行真实请求试验。
- `sidp-decode-step1/scripts/step1_report.py`：汇总 JSON/CSV、绘图、保守 gate。
- `tests/test_report.py`：汇总与 gate 的行为测试，数据是单元测试 fixture，不是模型测量。
- `tests/qwen2_5_vl_32b_wrapper/`：当前真实环境 testcase，包含已填写的配置、启动文本、复现说明及 `golden/` 参考报告与核心结论对照规则。

直接执行时在 `execution.runtime_workdir` 调用工具；自定义执行时按附加说明从 `agent_workdir` 发起命令。当前 wrapper 的同步限制已写入对应配置示例：显式传入 probe、launcher、test-script，间接调用的 `run_jsonl_chat_batch.py` 使用容器版本。直接执行不需要这层同步。

**当前已支持的案例不需要修改 SGLang 文件。** Probe 使用已有 `--forward-hooks` 的 factory 安装当前进程内的 `Scheduler.run_batch` / `ModelRunner.forward` 包装。脚本目录加入子进程 `PYTHONPATH`。不加载 probe 的普通启动不受影响，重启即可移除插桩。

## 1. 复现与冒烟

先核对端口归属和 GPU 是否空闲。示例 launcher 会清理 8080 端口上的服务，不能用它接管无关任务。下列命令展示当前案例的调用方式，预算与参数以本次配置为准。

直接执行时，先进入 `runtime_workdir`，并按 `execution.python_command` 设置命令数组。当前 wrapper 示例则在 `agent_workdir` 执行，改用 `PYTHON=(/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python)`；其他自定义入口按配置说明转换。

```bash
PYTHON=(python3)
PROBE=sidp/SIDP_SOP/sop_dev/step1/sidp-decode-step1/scripts/step1_probe.py
REPORT=sidp/SIDP_SOP/sop_dev/step1/sidp-decode-step1/scripts/step1_report.py
RUN_DIR=check_logs/qwen_step1_example

"${PYTHON[@]}" start_server_sidp.py --log-path "$RUN_DIR/smoke_server.log"
"${PYTHON[@]}" run_test.py --limit 4 --concurrency 1 --output "$RUN_DIR/smoke.results.jsonl"
```

检查成功响应、实际多模态 token、非零输出、无 OOM/推理异常。示例配置的 `runtime_only` 允许忽略 JSON/业务质量；选择 `business` 时还需按配置提供的标准检查。改变模型、精度或部署配置后重新冒烟。

## 2. 启动采集服务

```bash
"${PYTHON[@]}" "$PROBE" launch --launcher start_server_sidp.py --directory "$RUN_DIR" -- --log-path "$RUN_DIR/server.log"
```

同一模型/卡/显存/Graph 设置重启。唯一新增服务参数是 `--forward-hooks`。默认原生配置仍为 `mem_fraction_static=0.8`、Graph 最大 B=128。记录最终 pool 容量与实际 backend，不根据启动参数猜测。

`trace.<pid>.jsonl` 首行为 manifest，包含实际参数、GPU、框架文件 hash。后续逐步记录有效 B、每请求 seq_len、Graph padding B、活跃 KV/空闲/可回收容量、队列、retract 和 CUDA Event 时间。

## 3. 真实负载容量摸底

```bash
"${PYTHON[@]}" "$PROBE" trial --test-script run_test.py --directory "$RUN_DIR" --trial capacity_c1_r1 --phase capacity --concurrency 1 --limit 8 --cold-cache
"${PYTHON[@]}" "$PROBE" trial --test-script run_test.py --directory "$RUN_DIR" --trial capacity_c2_r1 --phase capacity --concurrency 2 --limit 8 --cold-cache
"${PYTHON[@]}" "$PROBE" trial --test-script run_test.py --directory "$RUN_DIR" --trial capacity_c4_r1 --phase capacity --concurrency 4 --limit 8 --cold-cache
```

这些是起始点，不是固定最佳扫描表。Agent 根据结果决定细化、增加 C/请求数或重复。`--cold-cache` 只清服务的可回收 KV，不删除媒体缓存；整个比较保持相同冷/热策略。保留实际 EOS/输出长度，不默认添加 `--ignore-eos`。

`capacity` 在模型 forward 前后记录 Event，稍后 query 完成事件，不逐步同步。末尾尚未完成的极少数事件可能要到下一次 forward 才写入；只聚合已落盘记录。trial 默认总时限 1800 秒，可用 `--trial-timeout` 调整；超时只停止本次客户端进程组，随后核对服务中是否还有未排空请求。每秒另存 `/v1/loads` 快照，不能用快照代替每步 batch。HTTP summary 包含 prefill、调度和排空，单独报告。

容量边界按实际工作负载定义：在持续供给下，提高 C 只增加等待，下一真实请求的 KV 已放不下，或者出现 retract/请求池约束。即使 KV 峰值为 85%，剩余容量小于一个真实请求也可能已到边界。可回收前缀缓存不等于活跃占用。输出最大观测 B、稳定区间及其上下文；不把单个峰值当稳定 B 上限。

## 4. 固定真实状态测 decode

```bash
"${PYTHON[@]}" "$PROBE" trial --test-script run_test.py --directory "$RUN_DIR" --trial static_c4_r1 --phase static --concurrency 4 --limit 8 --cold-cache --sample-every 64 --windows-per-batch 6 --replays 12
```

重复使用新的 trial ID（r2/r3）。工具在每种实际 B 的第 64、128…次 decode 调用取样，每个 trial/B 最多 6 个窗口。窗口内暂停调度，用真实 token、MRoPE、req-to-token 映射及完整 KV 重复同一次完整 forward，预热 2 次后测 12 次。它不是脱离实际状态的随机 token benchmark，也不扩展显存容量。

当前 Qwen full-attention 重复写同一当前 token 的 KV 槽，不推进状态；每个窗口对比原始与最后一次 logits（allclose + argmax）。不等价立即报错。Mamba/SSM、SWA、投机、多卡等不允许复用此假设，须另作适配。业务输出质量可忽略，重放等价检查不能忽略。

计时覆盖完整 `ModelRunner.forward`，包含 Graph 输入准备/attention/FFN/输出头，排除采样、HTTP、上下文准备、capture。CUDA Event 反映 forward stream 窗口耗时，可能包含 CPU 提交造成的空隙；另记录窗口 wall time。窗口边界同步，窗口内不逐步同步。

```text
Q_replay = B × repetitions / 总窗口时间
```

这是 forward 等效吞吐，重复执行没有生成相应数量的新 token。静态阶段的 HTTP 耗时被重放扰动，不可拿来比较服务吞吐。曲线只含实际出现且成功测量的 B；若缺某个 B，调整压力/请求集合后实测，不插值补造。

## 5. 汇总、判断与交付

```bash
"${PYTHON[@]}" "$REPORT" --directory "$RUN_DIR"
```

服务 idle 后运行报告。绘图环境需要 `matplotlib`；若在另一环境分析，先完整收集数据。产物为 `report/{curve,capacity,calibration}.json/.csv`、`curves.png/.svg`、`gate.json` 和 `report.md`。按实际上下文均值桶与 Graph/eager 分组，保留每请求长度和执行 B。图上的 min/max 是采样窗口范围，不是置信区间。`calibration` 对齐动态与静态的 B、执行 B、Graph 路径和上下文桶；差异超过 10% 时先排查分布/计时范围，不能提前退出。

没有确认容量边界时 gate 默认 `insufficient_evidence / do_not_early_exit`。Agent 在复核 trace 和请求需求后可写一个容量证据 JSON：

```json
{
  "confirmed": true,
  "largest_stable_batch": 3,
  "source_trials": ["capacity_c4_r1", "capacity_c4_r2", "capacity_c8_r1"],
  "required_context_bucket_starts": [12288, 14336],
  "reason": "这里填写实际证据：稳定窗口、队列、剩余 KV 与下一请求需求、软件限制排除。示例字段不是本模型已测结论。"
}
```

将文件作为 `--capacity-evidence <文件>` 参数交给 report。Agent 不能因为想得到退出结论而填 `confirmed=true`。默认提前退出门槛：代表性上下文内、容量边界附近至少 3 个可比 B、B 跨度至少 1.5 倍、每点至少 3 个独立 trial/9 个窗口、trial CV ≤3%、相邻和全段吞吐增益的保守观测上界均 <5%。Graph padding 比率跨度超过 10% 时不自动判为饱和；先核对执行档位。上述规则是工程门槛；工具的 envelope 不是统计置信区间，也不是更大 B 无收益的证明。

曲线仍增长、噪声大或范围太窄时不提前退出。Step 1 不预测更大 batch 是否继续获益；SIDP 净收益由后续适配后的真实实验回答。

连接出错按 `connection_retries` 有限重试；先核对运行环境中的 trial 是否已存在/完成，再决定恢复。脚本拒绝覆盖同名 trial。结束按 `lifecycle.on_finish` 保留或停止本次服务；使用配置中的停止命令前核对其作用范围。交付时说明服务状态，并在 `task_summary.md` 中记录预算使用、实际调用及未完成项。

## 本次已验证结果

[Qwen2.5-VL-32B 实测验证](results/qwen2_5_vl_32b/validation.md) 包含 B=1–5 曲线、三轮边界压力证据、计时对照和限制。汇总快照放在该结果目录，原始记录留在 `check_logs/qwen_step1_v1/`。这是当前 adapter 的实测验证，不表示已支持所有模型和任意启动入口。
