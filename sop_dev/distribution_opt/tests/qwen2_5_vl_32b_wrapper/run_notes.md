# 本轮执行记录

日期：2026-09-17。运行：`check_logs/qwen_distribution_opt_v1`。

## 固定输入与决策

- 用户明确将 4 和 6 带入本轮；6 的容量结论保留为暂定，不补扫 8+ 层。
- 每数量四套结构化 plan；固定单源是主方案。近均匀、增加尾部空间、多源均衡与成对分散均作为真实测量对象。
- 8 个独立 Qwen2.5-VL-32B BF16 服务 + round-robin router，原生 CUDA Graph，compute/DMA/Event/coord_none。未修改生产框架与用户真实请求脚本。
- 同一批 96 条原始多模态请求，C=80，两轮；自然 EOS。清空每个成员的 radix cache 后开始一轮，让共享 prefix 自然命中。沿用 runtime_only 性能验证范围。
- 纯 DMA 证据与 GPU UUID、模型配置、torch 和 raw IPC 源码均通过 prepare 核对。
- 生成顺序通过 seed=20260917 固定。完整顺序在 catalogue.json。每个配置只启动一次服务，两个请求重复轮不称作独立进程重复。

## 实际工具调用

以下命令在仓库根目录执行。复现需把运行 ID 改为新的名称。

```bash
/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python \
  sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_run.py prepare \
  --config sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/task_config.yaml \
  --run-dir check_logs/qwen_distribution_opt_v1 \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --probe sidp/SIDP_SOP/sop_dev/candiate_layers/scripts/capacity_probe.py \
  --bandwidth sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/golden/bandwidth.json \
  --sync-files sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_core.py run_test.py
```

实际随后执行相同文件参数的 `scan`（不传 --bandwidth）。`FORCE_SYNC_FORWARD_DIRS=sglang`、`ONLY_SYNC_BACK_DIRS=check_logs`、`SYNC_MODE=always`；间接调用的远端 `run_jsonl_chat_batch.py` 保留原文件并记录 hash。

准备过程生成全部 plan 和解释，运行过程核对 resolved layout 与 raw IPC。所有原始启动参数位于各配置的 launch.json；每轮测试 argv 在 r1/r2.trial.json。测量工具执行版本保留在运行目录 executed_tools/。

## 核查方式

原始观测指标是每卡 `Σ实际B / Σdecode GPU时间` 的速率之和，重复取均值；正式排序采用下文记录的公共输入桶标准化。与输入相同但包含 prefill 的客户端墙钟指标分别保存。增加公共 B/Graph B/context 桶诊断，避免仅根据 B 混合的变化解释通信布局差异。

纯逻辑测试覆盖完整 plan/source 流量约束、固定伙伴、尾部调整、双 buffer 尾部 join 以及 batch 混合归一化。复用探针的回退计数测试另行通过。实际每轮再交叉检查 hook 回退累计数与 worker 日志；不足或失败不能成为有效排名。

最终数字、前三名与限制以 [golden/products/analysis.md](golden/products/analysis.md) 和 [golden/products/report.md](golden/products/report.md) 为准；本文件不提前写入尚未得到的结论。

## 分析口径修订（测量不变）

在测完 n04_multi_pairs、n04_single_uniform、n06_single_uniform 后，观察到：两套 n4 plan 的原始均值均约 1038 token/s，但公共 B/Graph/context 覆盖约 94% 时，single_uniform 的 forward 约 38.82 ms，multi_pairs 约 39.67 ms。n6 single_uniform 原始两轮差约 2.7%，匹配后约 0.2%。这表明原始 batch 混合会掩盖布局差异。

因此把正式排序改为每个数量的公共输入混合分数，仍保留全部原始速率和 raw_ranking。这个决定在其余五套 plan 测完前作出，且不改变采样、请求、服务、候选、容量门槛或原始数据。

长运行继续使用启动时载入的原始测量代码；执行版本冻结在 executed_tools。全部测量结束后用新 report 分析代码重算报告，保留旧 products 为 products_raw_v1；新分析源码另存 executed_analysis。environment.json 的测量源码哈希不改写。最终 golden 同时包含新旧分析的来源。

## 最终结果与检查

- 9 个配置 × 2 轮 × 96 请求 = 1728 次请求执行全部成功。
- 同层数公共 B/Graph/context 分布比较：4 层最快/最慢差 2.19%，6 层差 2.95%；公共样本最低覆盖分别为 94.0%、78.7%。
- 正式前三：n06_single_tail（1157.95）、n06_single_uniform（1156.75）、n06_multi_uniform（1149.34）token/s。前两名约差 0.10%，接近并列；这些是匹配后的 decode forward 分数，不是最终业务墙钟吞吐。
- n04_multi_uniform/r1/rank6 发生一次 KV 回退，整套配置排除出正式排名。worker_6.log 第 186 行记录 2026-09-17 14:51:13 UTC 的 pool-full/retraction；之前实际 B=6、KV token 使用量 56616，池容量 56707。hook 与日志的回退计数完全一致。第二轮没有回退。
- 该回退不能证明多源布局本身降低了 KV 容量：同 n 的容量完全一致，请求组合与生成增长会影响调度边界。
- 6 个本阶段逻辑测试、15 个复用容量/回退探针测试、完整 golden 哈希/plan/KV 增量/数值复算/排名校验均通过。浮点复算允许 1e-12 归约末位误差，不放宽离散决策。
- 图已渲染并目视检查。全部实验服务已停止；最终 8 卡均无计算进程，逐卡 free_bytes=102245138432。

冻结结果入口：[golden/products/analysis.md](golden/products/analysis.md)。原始 78 MiB 证据保留于 check_logs/qwen_distribution_opt_v1；compact golden 保存实际测量摘要、plan、图、源码快照与原始文件哈希。
