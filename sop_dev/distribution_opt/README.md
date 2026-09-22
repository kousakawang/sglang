# distribution_opt：真实服务的待通信层分布搜索

输入是上一阶段选择的 layer 数量候补；输出是实测排名、解释差异的证据，以及进入最终业务验证的三套**完整服务组** fetch-plan。本轮搜索 Qwen2.5-VL-32B BF16 的 4/6 层，8 个独立 TP1/DP1/PP1 服务。6 层沿用用户确认的暂定候补身份，不改写上一阶段的容量结论。

## 用户如何启动任务

准备：已可用的 SIDP 模型适配、服务与真实请求配置、layer 数量候补、info_collect 带宽证据、空闲 GPU 和运行目录。复制 [任务模板](task_config.template.yaml)，填写模型/工作目录、部署、请求、采样预算和执行方式；模板中的 adapter 当前仅实现上述 Qwen/8 卡组合，换模型或 PP 部署须先扩展适配器，不能只改模型名。

`execution.mode: direct` 用于 Agent 已处在 GPU 环境；`custom` 的 wrapper/SSH/容器和文件传输规则写在 `extra_instructions` / `instruction_files`。工具不内置远端地址，也不会自动执行配置中的任意 shell 文本。Agent 按说明选择执行入口。

给 Agent 的启动文本可以直接写：

> 阅读 `sidp/SIDP_SOP/sop_dev/distribution_opt/agent_prompt.md`、该目录的 README.md，以及我的任务配置 `<task_config.yaml>`，完成分布搜索，保留前三个完整 plan 和实测证据。

本轮可直接复现的输入是 [testcase prompt](tests/qwen2_5_vl_32b_wrapper/agent_prompt.md) 与 [真实 YAML](tests/qwen2_5_vl_32b_wrapper/task_config.yaml)。结果在新运行目录的 `products/analysis.md`（比较解释）、`products/report.md`、`products/ranking.json`、`products/comparison.svg`、`products/top3/`；冻结参考位于 testcase 的 `golden/`。不要把新测结果覆盖 golden。

完成分布搜索后，将 `products/ranking.json` 和 `products/top3/` 交给独立步骤 [test_and_summary](../test_and_summary/README.md)。该步骤接入真实业务脚本，与 baseline 比较并生成标准报告，附逐 rank 的通信层、源 rank 和双 buffer 图。其业务吞吐与本阶段的 decode forward 指标分别报告。原有 [业务比较 testcase](tests/qwen2_5_vl_32b_wrapper/business_comparison/README.md) 保留为历史记录；新任务使用独立步骤的 prompt 和 YAML。

## Agent 的工作流

1. **检查前置证据和环境。** 确认数量候补、真实请求、缓存与 Graph 设置、FFN 适配、raw CUDA IPC 修复、GPU 映射。`prepare` 核对模型/IPC 源码/torch/GPU 与带宽证据，保存输入与框架哈希。完整服务组启动前检查占用；不杀别人的服务。
2. **生成并解释候选。** 为每个层数生成四套基础全 rank JSON，并检查偶数层、owner 层不 fetch、各源总 payload 均衡。`spacing_checks.json` 记录相邻 fetch、同 buffer 两步间距及首尾位置；开启 `search.gap_repair` 时，额外生成 `multi_uniform` 的间距修正版，保留原版及 `multi_pairs` 对照，去除重复布局。保存流量矩阵和依赖窗口参考，间距检查不等于阻塞判定。
3. **运行真实服务。** 新任务按 catalogue 的实际候补数运行：当前模板为原生 8 服务 baseline + 9 套 SIDP plan（原来的 8 套加 `n06_multi_gap_repaired`）；历史 golden 仍是 baseline + 8 套。每个配置同时启动所有成员再启动 router；不在 forward 中加入任何跨服务 barrier/投票。核对日志中的 resolved layout、raw IPC、原生 CUDA Graph、KV 容量。plan 顺序用固定种子打散，原生 baseline 放在开头。用户要求只整理已有数据时，不执行此步及后续实测。
4. **固定工作负载重复采样。** 各配置都执行同一批 96 条真实多模态请求、concurrency=80，重复两轮。保留原始 EOS/生成参数。每轮请求前清空各成员 radix cache；共享 prefix 在本轮自然命中。记录命中证据，不把“丢弃前 64 个 decode step”称作 prefix-cache 已充分预热。请求仍全部经过 router。
5. **比较吞吐与分布影响。** 采集指标采用真实 CUDA Event 的 decode forward；同时保存每卡 B/Graph B/上下文分布。对相同层数，按实际 B、Graph B、1024-token 平均上下文桶的公共覆盖做归一化比较，并据此排序。低覆盖必须标记不确定，不回退到原始混合硬选前三。完整请求墙钟耗时与输出 token/s 单独列为端到端诊断，它包含 prefill。
6. **保留前三与证据。** 按重复轮匹配后指标均值选前三套有效完整 plan；任何轮有 HTTP 失败、任一卡样本不足、Graph 不生效或 KV 回退都不进入有效排名。只有全部配置测完才正式导出 top3。重复范围重叠时说明近似并列；最终业务测试决定收益，不强行证明 SIDP 优于原生，也不把有限候选搜索称作全局最优。

## 理论生成器的具体规则

记 `G=8, L=64, S=L/G=8, n∈{4,6}`，r 是接收方，j 是待通信层的顺序。所有 plan 的 owner 是 `layer_id % G`，源权重始终常驻。两套接收 buffer，所以每卡净结构节省为 `(n−2)×810 MiB`，每个稳态 forward 收取 `n×810 MiB`，其中包含给下一轮第一个 fetch 层的数据。

| family | 规则 | 目的 |
|---|---|---|
| `single_uniform` | `G×floor(j×S/n) + (r+1)%G` | 主方案：固定单源、首层靠前、近均匀。每个 owner 恰好一个接收方，不依赖各 rank 到达时间即可避免多接收方出口争抢。 |
| `single_tail` | 将上式的 S 改为 S−1 | 保持相同通信伙伴，提前后面的 fetch 层，留更长尾部。代价是前面的窗口更紧。 |
| `multi_uniform` | `G×floor(j×S/n) + (r+1+j)%G` | 各顺序位置使用不同源置换，源总量均衡；跨 rank 自然错开，但一个源仍会服务多个接收方。 |
| `multi_pairs` | 第 p 对放在 `G×floor(p×S/(n/2))` 块内，owner 是 `(r+1+2p+k)%G, k=0,1` | 测试相邻 fetch 分组、组间长计算窗口。owner 模数回绕时一对最多相差 7 层，不能称作所有 rank 都严格相邻。 |

例如 `n4 single_uniform` 的 rank0 为 `[1,17,33,49]`，rank7 为 `[0,16,32,48]`。`n4 single_tail` 的 rank0 为 `[1,9,25,41]`。单源方案并不要求修改 owner 规则，只从固定 owner 已有的层里选择。

依赖参考忠于双 buffer：f0 在 forward 开始前就绪；f1 在 begin_forward 发起；fj 的 buffer 由 f(j−2) 消费完后释放；下轮 f0 在本轮倒数第二个 fetch 消费完后可以排队，受串行 DMA 限制；end_forward 等待尾部完成。小型依赖计算器将 attention/FFN 折算成单个均匀 layer 计算块，只使用该近似时间和纯 DMA 带宽，**不预测 HBM 争抢，也不替代真实模型 forward**。本轮 origin 37.894 ms 仅来自前一阶段参考，新的原生服务仍会重新测量。

首层前置、留尾部空间是布局偏好，不是数学证明的唯一最优。当前生成器保留有限、可解释的对照；新增候选必须使用新运行目录及配置版本，不能看完噪声后修改已有 plan。

### 相邻 fetch 检查与补充候补

新模板启用 `search.gap_repair: {enabled: true, families: [multi_uniform]}`；字段缺省或 `enabled: false` 保留旧版候补集合，便于使用冻结配置复现。四种基础生成规则不变。

- 检查所有 plan，记录 `f[j+1]−f[j]==1` 的位置，同时记录同 buffer 的 `f[j]−f[j−2]`、第二个 fetch、倒数第二个 fetch 和最后一个 fetch 的位置。相邻并不必然导致等待；`multi_pairs` 的相邻是刻意保留的对照。
- 只修复 `multi_uniform` 中被标记的 rank。固定首尾 fetch 与每个序号的 owner，因此层只能移动 G 的整数倍；层数、buffer 序号、源流量矩阵保持不变，未被标记的 rank 不改。
- 对每个被标记的 rank，以 `floor((最后层−首层)/(n−1))` 为最小间距的理论上界，向下寻找可行的最大间距（至少 2）。固定该间距后依次最小化改动位置数、移动距离总和、间距平方和；动态规划给出确定性的合法结果。
- 无合法修复或修复后与已有 plan 重复时，只记录原因。成功时追加候补，不替换原版；新增 plan 仍须经过同条件实测才能参与新任务排名。

当前 n=6 会追加 `n06_multi_gap_repaired`：rank 2/3/5/6 共移动 6 个位置，最小相邻层号差 1→9，同 buffer 两步间距最小值 10→18。n=4 不存在这个相邻问题，不追加修正版。首尾 fetch 保持不变，但 rank2 倒数第二个 fetch 提前，因此不能声称所有尾部预取窗口不变。

### 已归档的补充实测（本次没有重跑）

[间距修复 testcase](tests/qwen2_5_vl_32b_wrapper/gap_repair/README.md) 保存已有的 A–B–B–A 四轮实验、两份 JSON、原始日志/trace 和 [报告与分布图](tests/qwen2_5_vl_32b_wrapper/gap_repair/reference/products/report.md)。每轮 96 条请求、concurrency=80，每轮重新启动 8 个服务。

匹配 B/Graph/context 后，原版 1156.68 token/s，修正版 1156.59 token/s（−0.01%），未观察到稳定 decode 收益；请求阶段合并输出吞吐 −1.34%，两轮波动较大。两版 KV 均为 63,187 tokens/卡，384 条请求成功，无回退。结果支持保留修正版作为可实测候补，不支持凭相邻位置直接淘汰原版。

该 A/B 使用自己的共同样本与对照，不将其绝对值混入旧批次重算排名。旧 `golden/` 和已交付 best3 **n06_single_tail、n06_single_uniform、n06_multi_uniform** 保持原文件与顺序；新增结果作为旁附证据。

## 指标、有效性与边界

对每个 rank 选择 `waiting>0` 且 `occurrence>=64` 的 decode 样本：

`Q_rank = 1000 × Σ实际 batch_size / Σforward_ms`

整组原始观测 `Q = ΣQ_rank`，两轮取均值；该值保留作为诊断，正式排名使用下述共同输入混合。Event 在原生 ModelRunner.forward 前后记录，异步读取，不重放 forward、不改变模型计算，也不额外同步 GPU；SIDP 的 DMA 等待和 end_forward 尾部 join 包含在时间里。采样间隔 4，至少每卡每轮 64 个合格样本。它估算各卡持续执行 decode forward 的总速率，**排除了 prefill、CPU 调度与 forward 间空隙，不是整组请求墙钟吞吐**。

同数量的归一化比较合并同组 8 张 GPU 的样本，匹配 `(实际B, Graph padding B, floor(mean_context/1024))`，各 trial 等权构造公共输入混合权重。每个公共桶每轮至少 16 个样本，公共覆盖至少 50%。对每轮用共同权重计算 `Q_matched = 8 × 1000 × E[B] / E[forward_ms]`，重复轮取均值用于排名。原生 baseline 在自己的两轮间作同样标准化。它用于排除明显的 batch/context 混合差异；上下文桶、prefix-cache 实际状态及逐卡进度仍不完全相同，不能将小差异过度归因。跨 4/6 的排名保留各数量实测到的 batch 混合，不强行将两者压到同一个 B；各数量的公共样本分布可能不同，因此跨数量排名仍需最后业务验证。

同一 plan 两轮复用服务，是请求级重复；min/max 不是置信区间。全部样本相关，不把数千个 decode step 冒充数千次独立实验。输出一致性沿用前面适配阶段，本工具的 `runtime_only` 不新增逐 token 一致验收；不调整真实业务输入以制造不同分布的差距。

## 工具调用

在仓库根目录，`PYTHON` 表示 GPU 环境的 Python 或用户配置的 wrapper。以下参数中的文件须按自定义 transport 的要求同步：

```bash
PYTHON sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_run.py prepare \
  --config sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/task_config.yaml \
  --run-dir check_logs/<new_run_id> \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --probe sidp/SIDP_SOP/sop_dev/candiate_layers/scripts/capacity_probe.py \
  --bandwidth sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/golden/bandwidth.json \
  --sync-files sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_core.py run_test.py
```

将 `prepare` 换为 `scan` 执行全部配置（无需 `--bandwidth`，其他文件参数保留）。`measure --variant n04_single_uniform` 只执行指定配置；`status` 查询进度；`report` 只从已有证据生成报告；`stop` 按 PID/start_ticks 停止本运行登记的客户端及服务组。`scan` 会跳过已完成配置，但拒绝覆盖失败或半途目录；网络状态未知时先查 `status`，不要盲目重复提交。

停止与正常完成都会清理本实验服务。修改配置、模型/脚本、plan 后必须使用新的运行目录。工具不会覆盖 frozen golden。复现不要求绝对毫秒、前三名顺序完全一样；应保持 plan 合法、请求/指标定义一致、证据完整，并如实解释是否仍能分辨分布差异。

测量全部完成后，运行 `python3 scripts/finalize_report.py --run-dir <run>` 生成正式匹配排名与 `products/analysis.md` 的分布比较解释（脚本路径需相对于本目录或写完整仓库路径）。custom transport 时把 `distribution_core.py`、`analyze_results.py` 作为 `--sync-files` 显式传入。它只处理已有证据，不手工改写排名；旧版原始排名会先备份为 `products_raw_v1`，测量源码哈希保持原值，新分析代码保存在 `executed_analysis/`。`report` 负责统一的匹配后正式排名，`raw_ranking` 和 `scores` 保留原始混合结果；`selection_scores` 是正式分数。

本地纯逻辑校验：

```bash
python3 -m unittest discover -s sidp/SIDP_SOP/sop_dev/distribution_opt/tests -v
```

生产框架无新增修改；复用适配阶段 `run_case.py` 管理独立服务，复用 candidate 层数阶段的 `capacity_probe.py` 在真实 forward 上采样。本阶段包含自己的 plan/比较/报告工具，避免改变前面阶段的 golden。
