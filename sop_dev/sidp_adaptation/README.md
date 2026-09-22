# SIDP 模型适配：Agent 工作流与验收约定

状态：已实现 Qwen2.5-VL 原始精度 FFN 的接入；具体模型与拓扑的验收范围以 testcase 实测报告为准。当前案例为 Qwen2.5-VL-32B-Instruct BF16、8×TP1/DP1/PP1，参见 [复现入口](tests/qwen2_5_vl_32b_wrapper/README.md)。

本阶段位于 Step 1 之后、显存与 batch 容量换算之前。Agent 根据用户配置完成目标模型的 FFN SIDP 适配，以整组服务的端到端结果、KV cache 容量增量和耗时检查确认评测就绪。Step 1 的“不提前退出”是继续适配的依据，最终吞吐收益留到后续实测搜索。

## 1. 输入与启动

复制并填写 [任务配置](task_config.template.yaml)，然后发送 [启动 prompt](agent_prompt.md)。配置引用已有 Step 1 的任务 YAML 和报告，复用模型、精度、真实负载及执行环境；本阶段另行指定整组服务的 GPU、端口、router 和实验预算。

配置由 Agent 读取，不是现有 CLI 的 `--config` 输入。`source_task_config`、`step1_report` 及 `execution.instruction_files` 的相对路径，以本适配配置所在目录为基准；被引用的 Step 1 配置内部路径仍按其自己的目录和规则解释。

上述约定针对通用模板；Qwen testcase 另附 [run_case.py](scripts/run_case.py)，接受其带 `case_runtime` 扩展的实际配置，提供 launch/trial/snapshot/stop/report 命令。它是该案例的执行工具，不将通用模板中的任意执行方式自动转成命令。

`execution: null` 表示复用来源配置的执行方式，`artifacts: null` 表示复用其产物根目录；需要改为直接在服务器执行时，按 Step 1 的对应配置结构完整填写。显式覆盖的 block 整块替换，不做隐含的深层合并。Step 1 的单服务 GPU、端口、trial 设置、golden 对照和收尾要求不直接沿用到本阶段。

`deployment.gpu_groups` 每项表示一个完整服务占用的物理 GPU。例如 8 张卡可配置 8×DP1，或 4×PP2；N 取组数，两边均为 N 个服务。按本次原始 TP/DP/PP 拓扑核对 GPU 数量，当前外部 SIDP 路径以 TP1/DP1、可选 PP 为范围。只适配和声明本次验收覆盖的组合。

## 2. 固定适配范围

- 默认共享 decoder 的 FFN 权重，沿用模型精度与必要辅助 tensor；attention、视觉模块、embedding 等保持原始执行方式。
- N 个独立服务在初始化阶段完成 SIDP 关联、owner 发布及接收 buffer 设置，再进入原生 SGLang CUDA Graph capture 和服务就绪。原生 PP 服务以整组作为一个 member，同 stage 跨服务关联。
- 显式使用 `--sidp-prefetch-policy compute --sidp-copy-backend dma --sidp-slot-sync event`，保留计算与通信 overlap；固定 owner pull，按照计算顺序预取。
- 使用 `coord_none`：不启用动态 owner、动态带宽争抢决策、device barrier、运行期 host 投票或统一调度。初始化 rendezvous 与 IPC 信息交换保留。
- 支持 `--sidp-fetch-plan`，以重启完整服务组切换 plan；Graph 使用 SGLang 原生 capture/replay。

### 常驻层与 fetch 集

设本 rank/stage 实际持有的层集合为 S，owner 层为 O，plan 指定的待通信层为 F：

```text
F ⊆ S，且 F ∩ O = ∅
本地常驻 FFN = owner 层 O ∪ 未选为 fetch 的非 owner 层 = S − F
```

单 stage、world=G 时 `owner(L)=L%G`。因此 G=8、rank=0 的 0、8、16、24……层恒常驻作为源，不能被放入自己的 fetch 集。PP 使用现有段内规则 `owner(L)=(L−stage_start)%G`，按实际 stage 范围过滤全局层号；不要对每个 PP stage 直接套未减偏移的全局取模。

保留当前双缓冲约束：每个 rank/stage 的 fetch 数为偶数，零也合法。每个成员读取同一份完整 plan 的对应行，owner 常驻规则与框架一致。计划中的层数量按每个 rank/stage 记录，不只给一个全局总数。

## 3. Agent 实现流程

1. **固定输入与比较条件。** 读取配置、Step 1 产物和实际代码，确认完整服务组的资源、模型、请求、缓存、Graph 和 router 参数。记录来源代码版本与部署命令；原始单服务 launcher 中的固定 GPU/端口须正确参数化。
2. **检查并完成模型适配。** 复用已有 Gemma4 SIDP 基础机制，检查目标模型的 FFN 权重发现/重绑、layer 编号、forward 消费点、ready/consume Event、跨 forward buffer 生命周期及原生 Graph 接入。基础机制以代码检查为主，记录代码位置和结论。
3. **部署实际生效的代码。** 直接执行或 wrapper 路径均按配置处理。确认修改的模型与框架文件已在运行环境生效，不能只同步启动入口后假定间接依赖也更新。
4. **构造少量代表性合法 plan。** 默认生成 A/B/C 三份：A/B 在每个 rank/stage 的 fetch 数相同、位置不同；C 使用不同 fetch 数。优先选择形状兼容、能体现 KV 增量的层数，保留 owner 与偶数限制。这里验证排布能力，不搜索最优分布。
5. **执行第 4 节三类验收。** 完整启动 N 个普通服务建立基线；随后逐个 plan 启动完整的 N 个 SIDP 服务并经过相同 router 测试。可分轮复用同一组 GPU，无需两种部署同时存在；每轮等全部成员就绪后发请求。
6. **交付评测就绪结论。** 汇总 plan 生效、输出对比、耗时及每卡最终 KV 增量，说明实际支持范围与未解决问题。完成本阶段后停止，后续另做 KV 增量到 batch 的换算和分布搜索。

全程按照配置管理本次服务、预算和重试。复用已经验证的基础设施；本轮不把空 plan、逐 Event、单独 eager/Graph、逐成员直连、故障注入等再扩成必跑测试矩阵。仅在代码修改或端到端失败确实暴露问题时，做有针对性的定位与复测。

## 4. 仅保留三类端到端验收

三类验收共用 baseline + A/B/C 的部署与请求结果，不重复组织独立试验。每个 SIDP 测试都启动完整关联组，不用单个 SIDP member 与基线作比较。baseline 同样使用 N 个独立正常服务、相同 GPU 总数及每服务部署方式。

| 验收 | 做法 | 检查内容 |
|---|---|---|
| 相同层数、不同分布 | 比较 A/B；每个 rank/stage 的 fetch 数一致、层位置不同 | 从启动后的实际解析结果确认 plan 生效；同一请求输出与 baseline 一致，端到端正常完成 |
| 不同待通信层数 | 比较 A/C 与 baseline，使用相同显存比例、KV dtype、Graph 和框架配置 | 读取每张卡/PP stage 初始化与 capture 完成后的最终 KV 容量，报告增加多少 token；比较层数与 KV 增量的关系 |
| 整组 router 对比 | 一批固定请求经 `sglang-router` 分别发送给 N 个正常服务与 N 个 SIDP 关联服务 | 按请求 ID 对齐输出，比较总耗时、请求耗时和异常；由访问日志或计数确认 router 实际覆盖多个成员 |

默认使用相同 `round_robin` 策略、请求并发、样本集合、媒体缓存条件和生成参数。响应可能乱序，应按请求 ID/输入索引比对模型输出与停止原因，排除时间戳和响应 ID 等传输字段。输出等价性与业务答案质量分开判断；Qwen2.5-VL 的业务 JSON 格式不作为验收门槛。

若原始请求使用随机采样而无法稳定对比，先明确原因，再按用户任务允许的范围为两侧采用同一套可复现参数；保存实际参数，不能把随机输出差异静默判成适配成功。

**输出要求一致；耗时用于对比变化和检查异常。** SIDP 有通信开销，各 plan 耗时可能不同，无需与 baseline 数值相等。记录总完成时间、请求耗时分布、超时/失败和是否出现无进展等现象；可复现的异常须定位。较慢的合法 plan 可以作为后续收益搜索的输入，本阶段不要求吞吐必然提升。这里的端到端时间包含 prefill、调度和排空，不能标成纯 decode 吞吐。

框架已有权重释放与 KV 扩容路径，本阶段直接使用最终 KV 容量增量验收显存效果：

```text
delta_kv_tokens[member,stage,plan]
  = final_kv_tokens_sidp[member,stage,plan]
  − final_kv_tokens_baseline[member,stage]
```

无需另建完整显存账本或把 `nvidia-smi` 占用下降作为通过条件。代表性非空 plan 应展示 KV 增量；无增量时检查实际 plan、释放路径或容量上限并说明。Qwen2.5-VL 当前为单个普通 KV pool；PP 的逐 stage 容量保留分别记录，不将各 stage token 容量相加当作每服务可用 token 容量。

## 5. 交付

在新的运行目录保存：

- `task_config.input.yaml` / `task_config.resolved.yaml`：输入与实际执行规格；包含 GPU/member/stage 映射、代码版本、完整命令和 router 参数。
- `plans/`：A/B/C 等实际使用的 plan，及每个 member/stage 解析后的 owner、常驻层和 fetch 层清单。
- `baseline/`、`sidp/<plan_id>/`：服务/router 日志、按请求 ID 对齐的输入与输出、请求结果和耗时统计、最终 KV 容量。
- `report.md`：代码检查与适配改动、三类测试结果、输出差异、耗时比值、逐卡 KV 增量及服务最终状态。
- `evaluation_readiness.json`：`ready`、实际支持的模型/精度/拓扑/执行组合、各项证据路径与阻断原因。仅在适配和三类端到端验收完成后设为就绪；它不代表已证明 SIDP 有吞吐净收益。

当前 testcase 的代表目标可沿用 Qwen2.5-VL-32B 与原始视频负载；整组 GPU 的使用范围由本阶段配置提供，不能将 Step 1 对 GPU 0 的资源约定扩大为默认占用所有卡。

已有可复现案例：

- [Qwen2.5-VL-32B，8 个独立 DP1 服务](tests/qwen2_5_vl_32b_wrapper/README.md)：实际配置、Agent prompt、完整运行命令与 golden 参考。该案例的变体目录直接位于运行根目录下，例如 `plan_a_spread8/`，作用与上面的 `sidp/<plan_id>/` 相同。

## 6. 复用入口

- [独立服务说明](../../../sidp_independent_service/README.md)、[PP 独立服务说明](../../../sidp_independent_service/PP模式SIDP启动与测试.md)：现有拓扑、关联和 router 入口，示例模型为 Gemma4，使用前参数化目标模型。
- [SidpManager](../../../../sglang/python/sglang/srt/layers/sidp/sidp_manager.py)、[server_args](../../../../sglang/python/sglang/srt/server_args.py)：fetch-plan、owner、Event 和参数约束。
- [Gemma4 forward](../../../../sglang/python/sglang/srt/models/gemma4_causal.py)、[ModelRunner](../../../../sglang/python/sglang/srt/model_executor/model_runner.py)：已验证的接入方式与模型初始化。
- [Qwen2.5-VL](../../../../sglang/python/sglang/srt/models/qwen2_5_vl.py)、[Qwen2 decoder](../../../../sglang/python/sglang/srt/models/qwen2.py)：本次目标模型的代码检查起点。

这些是已有代码与脚本，不是通用适配 CLI；Agent 根据实际版本复用并补齐必要能力。
