# Step 1 实测报告

静态指标：真实多模态 decode 状态上重复完整 ModelRunner.forward；不推进输出、不计采样。
CUDA Event 测得 forward stream 的窗口耗时（含提交间隙），不是纯 kernel busy time。
不同上下文桶与 Graph/eager 路径分别绘图；上下文桶仅用于分组，仍需核对完整长度分布。

结论：`do_not_early_exit` / `insufficient_evidence`。No reproducible plateau covering the required context groups near the confirmed boundary.
该结论不预测更大 batch 或 SIDP 的收益。

![实测曲线](curves.png)

| B | 执行 B | 上下文均值桶 | 窗口/独立 trial | ms/forward | 等效 token/s |
|---:|---:|---|---:|---:|---:|
| 1 | 1 | 12288–14336 | 6/1 | 22.816 | 43.83 |
| 1 | 1 | 14336–16384 | 6/1 | 23.074 | 43.34 |
| 2 | 2 | 12288–14336 | 6/1 | 26.601 | 75.19 |
| 3 | 4 | 12288–14336 | 6/1 | 30.626 | 97.96 |
| 4 | 4 | 12288–14336 | 2/1 | 33.364 | 119.89 |
| 4 | 4 | 14336–16384 | 4/1 | 33.506 | 119.38 |
| 5 | 8 | 12288–14336 | 6/1 | 37.571 | 133.08 |

容量数据包含填充与排空；p95/最大值不是稳定容量证明。
确认边界需结合 trace 中的等待队列、不可回收活跃 KV、下一个真实请求所需 token、retract 和请求池上限。
动态试验的客户端 summary 只表示端到端服务性能；静态采样阶段的客户端耗时被重放扰动，不用于服务吞吐。

动态/静态计时对照见 `calibration.json`：同 B、执行 B、Graph 路径和上下文均值桶；仍需核对完整长度分布。
不将 HTTP TPOT 作为该对照的 forward 时间。
