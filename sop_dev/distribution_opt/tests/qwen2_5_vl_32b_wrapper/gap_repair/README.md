# n06_multi_uniform 间距修复：已有 A/B 数据归档

本 testcase 接收上一轮已经完成的真实测量。本次只复制与离线核对，没有启动服务或重新测试。将 [agent_prompt.md](agent_prompt.md) 交给 Agent 即可检查。

| 匹配后 decode 指标 | 原版 | 修正版 |
| --- | ---: | ---: |
| forward ms | 40.0392 | 40.0423 |
| token/s | 1156.68 | 1156.59 |

Decode 变化约 −0.01%，没有稳定提升证据。请求阶段合并输出吞吐为 481.85→475.39 token/s（−1.34%），波动较大，不据此断言稳定退化。每卡 KV 均为 63,187 tokens；384 个请求成功、无 KV 回退，实验结束服务已清理。

## 已有输入与产物

- [完整报告](reference/products/report.md)：逐轮数据、逐 rank 间距、C/源 rank 分布图，红蓝区分接收 buffer。
- [结构化结果](reference/products/summary.json)、[原版 JSON](reference/inputs/n06_multi_uniform.json)、[调整版 JSON](reference/inputs/n06_multi_gap_repaired.json)。
- [真实配置](reference/inputs/config.json) 与 [预先固定的协议](reference/protocol.md)：8×TP1/DP1/PP1，96 请求/C80，Event 每 4 步采样；ABBA，每轮独立重启。
- `reference/runs/`：全部四轮原始请求、日志、Event trace、resolved layouts 和清理记录。
- [归档清单](reference/archive.json)：185 个原始文件的哈希、源目录、保留的原 ranking/top3 哈希。`reference/executed_sources/` 为当时执行源码。

`reference/` 是原实验目录的原样快照，里面的 README/tools 保存当时路径及实验前的源码约束；不要移动后直接执行其中的远端驱动器或旧分析脚本。下面的独立校验入口支持归档路径，且不调用 GPU。原实验期间“没有修改 SOP”的记录指当时实验；本次才将策略接入当前生成器。

## 离线核对

从仓库工作目录执行：

```bash
python3 -B sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/verify_gap_reference.py \
  --reference sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/gap_repair/reference \
  --original-reference sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden
```

脚本核对原始文件哈希、384 个请求、resolved plan、由原始 trace 重算的 decode 数据与公共桶匹配、KV/清理状态，并确认新生成器恰好多出 n06_multi_gap_repaired、其执行布局与实际测试 JSON 完全一致。允许跨 Python 版本末位浮点归约差异，不允许布局或离散结论漂移。

本轮结果不跨批次混入旧排名；旧 best3 仍是 n06_single_tail、n06_single_uniform、n06_multi_uniform。原 golden 不增删或改写文件。未来新任务启用 `search.gap_repair` 后，修正版与原版一起进行同条件实测，再按新批次数据决定排名。
