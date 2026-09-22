# Golden：当前 Step 1 的参考结果

本目录原样复制自 `sidp/SIDP_SOP/sop_dev/step1/results/qwen2_5_vl_32b/`。参考运行日期为 2026-09-16，run ID 为 `qwen_step1_v1`，框架 commit 为 `8f275f995e`。原始 trace 和请求日志仍位于工作区的 `check_logs/qwen_step1_v1/`，未重复复制。

入口是 [实测报告](report.md)、[曲线](curves.png) 和 [验证说明](validation.md)。JSON/CSV、SVG、容量证据及 gate 一并保留，用于核对报告的依据。

## 核心结论

在同一模型、H20 单卡、TP1/DP1/PP1、无 SIDP、`mem_fraction_static=0.8`、原始视频负载和可比上下文下，复现应保持以下结论：

| 检查项 | Golden 预期 |
|---|---|
| Step 1 决策 | `gate.action = do_not_early_exit`：继续后续评估，不因当前曲线已饱和而提前退出 |
| 当前曲线的解释 | 已测范围内吞吐随 B 增大总体上升，没有证明容量边界附近出现可重复的饱和平台；不要求每个相邻采样点严格单调 |
| 容量外判断 | `predicts_larger_batch_gain = false`、`predicts_sidp_gain = false`；不能将本次结果解释为已证明更大 batch 或 SIDP 有收益 |
| 运行与测量有效性 | 真实多模态请求成功运行，静态重放通过 logits allclose / argmax 检查；业务 JSON 格式与准确率不作为性能验收条件 |

这些是回归预期，必须由本次独立测量支持。核心结论改变时记录为回归差异，排查环境、输入、上下文分布、采样及计时；不能修改测量或判定来匹配 golden。若环境或负载不再可比，明确记录“不可比”；运行未完成或证据不足以核对上述结论时，记录“证据不足”，不能仅凭 gate 为 `do_not_early_exit` 判定复现通过。

## 哪些内容允许不同

- 报告措辞、run ID、时间戳、trial 名称、压力搜索顺序、请求数量和独立重复次数可以不同。
- 耗时、吞吐、KV 峰值和窗口数不做逐字段相等判断，结合上下文、Graph 档位及重复测量波动解释差异。
- 原始 `gate.observation = insufficient_evidence` 包含独立静态重复不足的限制；新实验补足重复后，原因和证据充分性可以改善，不要求保留旧报告的缺口。
- `largest_stable_batch = 5`、KV 池 50,253 token、B=1–5 的参考曲线用于定位变化。B=5 的容量证据限定于最初 16 条真实请求和当时的调度/缓存配置，不是所有请求组合的绝对上限。同等条件下明显偏离应排查，不能直接忽略。

## Agent 如何对照

先完成本次数据采集、报告和判断，再将新结果与本目录对照。在本次运行目录的 `task_summary.md` 中增加“Golden 对照”：逐项记录核心结论、新结果的文件或 trial 依据、状态（符合 / 回归差异 / 不可比 / 证据不足）及数值差异的解释。

保留本次 `report/gate.json` 的原始工具输出。不得用 golden 数据补齐本次曲线或容量证据，也不自动更新 golden；确认基准需要改变时，另行说明原因并由用户决定更新。
