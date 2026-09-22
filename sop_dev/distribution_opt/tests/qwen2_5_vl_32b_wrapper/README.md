# Qwen2.5-VL-32B：8 个独立服务的 4/6 层分布搜索

直接将 [agent_prompt.md](agent_prompt.md) 交给 Agent，使用 [task_config.yaml](task_config.yaml)。该配置保留本轮真实模型、请求、GPU、服务参数和 wrapper 说明；在 GPU 服务器本地复现时，将 execution 改为 direct 并填写当地工作目录即可。

准备 8 张空闲 H20、`/data00/models/Qwen2.5-VL-32B-Instruct`、原始多模态 JSONL 与 `/mnt/tt_data`。模型需包含前面 SIDP 适配与 raw CUDA IPC 修复。端口 8100–8107、8080、29500 必须空闲；工具只停止自己登记的进程。

本轮运行目录：`check_logs/qwen_distribution_opt_v1`。复现务必使用新 ID，不覆盖历史目录。执行命令见 [阶段 README](../../README.md)；本机的 PYTHON 替换为 `/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python`。

完成后检查：

- `products/analysis.md`：本轮分布差异、公共桶对照及后续验证输入。
- `products/report.md` / `comparison.svg`：实测表格与图。
- `products/ranking.json`：每配置重复范围、KV 回退、相同层数公共 B/Graph/context 桶对照及前三名。
- `products/top3/`：三套完整的 8-rank plan，可以直接作为后续业务测试输入。
- `catalogue.json` / `plans/`：全部候选的流量矩阵、首尾位置、理论依赖参考和实际 JSON。
- 每配置目录：启动命令、resolved layout、server_info/KV、每轮结果、prefix 命中、原始 trace、清理状态。

`golden/` 保存本轮实际产物及其哈希；`golden/archive.json` 同时列出未压进参考目录的全部原始日志/请求/trace 的 SHA256 和源运行位置。`golden/executed_tools/` 是实际测量执行版本，`golden/executed_analysis/` 是最终分析版本；复现方法变化时不能用新代码伪装成旧实测。

校验已冻结参考：

```bash
python3 sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/verify_reference.py \
  --reference sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden
```

这不是固定性能数字的单元测试：plan 合法性、完整请求集合、指标算术、证据和清理状态必须一致；绝对耗时、最终名次和收益允许变化。若新测试无法在噪声范围外区分布局，就报告“未分辨”，不为了突出阶段价值而挑选有利结果。

当前 `task_config.yaml` 已为未来新任务启用相邻 fetch 检查及额外修正版，会产生 9 套 SIDP 候补。原批次 `golden/task_config.input.yaml` 没有该选项，仍对应 8 套候补；缺省配置保持旧行为。已有 golden 与 best3 不重新生成。

新增一轮间距修复 A/B 的完整证据在 [gap_repair](gap_repair/README.md)。它有独立的离线 prompt 和校验入口，使用已有数据，无需启动服务。归档结果为 decode 基本持平（−0.01%），保留原 best3。

参考校验对跨 Python 版本浮点归约使用 1e-12 的相对/绝对容差；文件哈希、plan、离散决策与排名严格核对。

本轮实际结论：匹配后，同层数布局差异约 2.19%（4 层）和 2.95%（6 层）；前三为 n06_single_tail、n06_single_uniform、n06_multi_uniform，前两者近似并列。n04_multi_uniform 的一轮 KV 回退使其被排除。完整解释见 [golden 分析报告](golden/products/analysis.md)，执行细节见 [run_notes.md](run_notes.md)。
