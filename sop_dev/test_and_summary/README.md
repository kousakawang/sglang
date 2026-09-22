# test_and_summary：真实业务复核与标准报告

接收 `distribution_opt/products` 中的 **best3 完整服务组 plan**，接入用户的真实业务测试脚本，与相同部署资源下的原生服务组比较。最终按业务吞吐交付最佳已测配置及证据，不沿用 decode 搜索的名次，也不重新搜索层数和布局。

本阶段已从 distribution_opt 拆出。服务执行器为 [run_business.py](scripts/run_business.py)，复用适配阶段的服务生命周期工具；旧 `compare_candidates.py` 保留兼容入口，历史 golden/reference 不改写。当前执行与证据解析适配器是 Qwen2.5-VL BF16、8×TP1/DP1/PP1；换模型、PP 或测试客户端协议，需要补齐适配器，不能只改模型名。

## 用户准备和启动

1. 准备 distribution_opt 的产物目录：`ranking.json` 必须完成筛选，`top3` 显式列出三个名称，`top3/<名次>_<名称>.json` 是完整服务组计划。这里不按 glob 的文件顺序猜名次。
2. 提供可运行的业务测试脚本、真实数据、模型与服务配置、router、请求数/concurrency、生成参数和缓存策略；保留原生对照。如果只整理已有实验，提供完整运行目录或本阶段冻结的紧凑证据。
3. 复制 [task_config.template.yaml](task_config.template.yaml)，选择 `task.mode: measure`（实际服务实验）或 `report_only`（只读已有结果）。`execution.mode: direct` 用于 Agent 已在执行环境；wrapper/SSH/容器规则放在 `extra_instructions` / `instruction_files`。所有相对路径以执行命令的工作目录为基准，通常是仓库根目录。
4. 将下面的文本交给 Agent：

> 阅读 `sidp/SIDP_SOP/sop_dev/test_and_summary/agent_prompt.md`、该目录 README.md 和我的配置 `<task_config.yaml>`，完成本阶段。严格按 task.mode 执行。

本轮 testcase 使用 [真实离线配置](tests/qwen2_5_vl_32b_replay/task_config.yaml) 和 [启动文本](tests/qwen2_5_vl_32b_replay/agent_prompt.md)。**本轮只重放已有数据，没有重启服务、压测或采集新的性能数据。**

## Agent workflow

1. **接收 best3 并固定实验规格。** 核对完整三套 plan、模型/拓扑、FFN/owner/双 buffer 规则与现有服务能力。baseline 必须保持相同卡数、服务数、精度和业务请求。业务阶段的请求数、并发可以独立设置，但各方案之间保持一致。
2. **选择执行路径。** `report_only` 直接检查证据；不调用 GPU preflight、服务 launch/stop 或业务客户端。`measure` 固定 baseline → 三套方案 → baseline 的顺序，每套 SIDP 同时启动全部关联成员后经 router 测试；不安装 forward 采样 hook。当前适配器每轮清空 radix cache 后自然命中，每套候选默认两轮。原始 EOS/请求内容不变。
3. **校验实际执行。** best3 文件、实验 plan、运行时 resolved layout 一致；核对全 rank、owner、Graph、KV、请求/输入 token、错误、KV 回退和清理状态。完整结果缺失或失败时不能生成“正式最佳方案”。回退计入业务耗时并标出，不丢弃慢请求。
4. **生成标准指标。** 输出每轮耗时/token/成功失败、合并输出吞吐与 baseline 增幅、KV 容量及逐 rank decode batch 日志分布。客户端 concurrency、日志采样 batch、纯 decode forward 性能分别解释。
5. **生成布局图和解释。** 在一张大图中将同一 rank 的三种分布紧挨排列，统一层号轴；baseline 用全 C 的公共行表示。每个 rank、每个 layer 一个位置：C 表示本地 FFN，数字表示源 rank；红色为 recv_buffer_1，蓝色为 recv_buffer_2。全部层仍计算。颜色按 fetch 序号交替；必须核对框架规则，不能按 layer ID 奇偶涂色。保留单方案图和 fetch/source/buffer 表，解释固定伙伴和多源轮换的区别。
6. **交付。** 按真实业务吞吐保留最佳已测 plan，列明波动、验收范围和源数据。无收益则保留 baseline；不以预期结论覆写数据。层布局图不是 DMA 时间线，不能凭图推断实际重叠或争抢耗时。

报告还生成 `retest/{baseline,<各方案>,all}.json` 和对应的可复制命令。配置引用报告附带的原始 plan，保持模型、服务、请求及原重复轮数；单独方案用于复核自身，`all` 保留完整 baseline→三方案→baseline 顺序。命令中的执行入口按 direct/custom 选择，每次使用新运行目录。生成配置和命令本身不执行测试；本轮报告格式调整没有运行 GPU。旧 testcase golden 保留原版外观，数据、证据、plan 和单图仍逐字核对，新版新增合并大图及复测入口。

## 只整理已有数据：本轮执行方式

以下命令使用本地标准库 Python，无 GPU 依赖；输出必须是新目录：

```bash
python3 sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/build_report.py \
  --evidence-dir check_logs/qwen_candidates_vs_baseline_v1 \
  --distribution-products sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products \
  --evidence-level full \
  --out-dir check_logs/qwen_test_and_summary_new
```

`full` 核对原始请求 JSONL、summary、客户端日志哈希、逐请求 usage、worker HTTP 计数、配置和实际布局。`compact` 核对冻结 manifest、trial/summary 算术、计划和布局，不重新验证缺失的原始响应/完整日志。两种模式在报告中明确区分；紧凑 testcase 可在没有远端和原始大日志的环境运行。

生成的 `evidence/` 是可独立重放的紧凑输入，保留原始文件字节和 manifest；不修改源目录。`summary.json` 记录消费文件与原始结果哈希。已有脚本的 `report` 子命令只生成运行聚合，标准报告应使用本阶段的 `build_report.py`。

## 新实验时的工具调用

`PYTHON` 表示目标 GPU 环境的 Python 或用户配置的 wrapper。Agent 先读 YAML，然后在目标工作目录调用；`inputs.distribution_products` 会自动展开 best3 和测试 block，不需要手工重排 JSON：

```bash
PYTHON sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/run_business.py preflight \
  --run-dir check_logs/<fresh_run_id> \
  --sync-files sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/business_core.py

PYTHON sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/run_business.py run \
  --config <task_config.yaml> \
  --run-dir check_logs/<fresh_run_id> \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --sync-files sidp/SIDP_SOP/sop_dev/test_and_summary/scripts/business_core.py \
    run_test.py <ranking.json> <plan1.json> <plan2.json> <plan3.json>
```

wrapper 使用时，间接读取的 ranking、三个 plan 和依赖 Python 文件必须显式同步到**配置对应路径**。报告若也在远端生成，同步 `business_core.py` 和 `render_report.py`；也可以取回结果后在本地生成。真实客户端当前复用用户的 `run_test.py` 及其远端业务脚本，不改真实输入以制造收益。执行需要 CUDA PyTorch、SGLang/router、PyYAML、NVML；报告仅需 Python >=3.9 标准库。

`status --run-dir` 查看当前状态；传输失败先核实状态，不盲目重提。`stop --run-dir --runner` 仅清理该实验登记且 PID 身份匹配的进程。新测量结束后用 `build_report.py --evidence-level full` 生成正式报告。本轮没有执行这些 GPU 命令。

## 检查产物

| 文件 | 内容 |
| --- | --- |
| `report.md` | 标准业务报告：规格、每轮与聚合、baseline 对比、逐 rank KV/并发、三套布局、证据与结论 |
| `summary.json` | schema_version=1；结构化指标、输入与业务排名、逐 rank batch 直方图、来源及校验级别 |
| `layouts.json` | 每格的 layer/source/buffer、完整 fetch 列表、接收方→源的层数矩阵 |
| `figures/throughput.svg` | 零起点业务吞吐图，附各轮点 |
| `figures/layout_*.svg` | baseline 和 best3 的各 rank 布局；源 rank 数字按 buffer 红/蓝着色 |
| `plans/` | 实际验证的完整计划 JSON，维持原文件字节 |
| `evidence/` | 配置、环境、计划、每轮 summary/trial、server_info、resolved layouts、清理记录及 manifest |

字段与图例契约见 [report_contract.md](report_contract.md)。当前从完整历史证据生成的报告在 `check_logs/qwen_test_and_summary_v1/report.md`；可复制重放的参考是 [testcase golden/report.md](tests/qwen2_5_vl_32b_replay/golden/report.md)。两者性能结论相同，前者做完整原始证据检查，后者是 compact 重放。

离线检查：`python3 -m unittest discover -s sidp/SIDP_SOP/sop_dev/test_and_summary/tests -v`。它不启动服务或访问 GPU。
