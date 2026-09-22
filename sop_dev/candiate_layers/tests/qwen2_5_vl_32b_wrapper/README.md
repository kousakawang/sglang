# Qwen2.5-VL-32B 候补层数 Agent testcase

复现入口为 [task_config.yaml](task_config.yaml) 和 [agent_prompt.md](agent_prompt.md)。需要目标服务器上的模型、原始多模态 JSONL、媒体缓存、修复后的 SIDP 框架，以及八张空闲 H20。

本次实际运行记录见 [run_notes.md](run_notes.md)：已确认 2/4 层，保留 4 层；6 层因 KV 回退未确认容量，8–56 层未测。golden 是这次真实的部分筛选结果，不能作为“已完成全部候补筛选”的证明。

本地 Agent 使用 YAML 指定的 Python wrapper。Agent 已在服务器时，把 `execution.mode` 改为 direct 并填写实际工作目录，使用 python3；无需 wrapper。模型和数据路径属于运行环境。配置的 inputs 引用相对本 YAML；GPU 工具所需文件通过明确的命令行参数同步。

遵循上级 README 的 prepare/scan 或逐点命令。原生组与 SIDP 组均保留八服务和 round_robin router。原生基线重新测量；历史 Step1 B=5 不作为期望答案。每轮所有请求成功后才提取容量；保留每卡等待、KV 和实际 Graph 证据。

`bandwidth.json` 复用 info_collect 已完成的八卡真实 DMA 测量，prepare 校验 GPU 映射、模型配置和 raw IPC 源码指纹。当前实验不沿用修复前 info_collect 的 KV 容量，不改写历史适配文本比较的差异记录。

检查新运行目录的 `products/report.md`、`candidates.json` 和 `curves.svg`，然后核对每点 `capacity.json` 及引用的 trial/trace。原始记录放在 `check_logs/<run>/`；wrapper 结束后回收到本地同名目录。运行中的状态须在远端读取，不能以本地未更新判断任务失败。

`golden/` 在真实执行后归档参考报告与结构化证据，不预设候补层数。在线验证不要求浮点时延或 router 分配完全相同；必须满足相同采集口径、容量证据完整、plan 合法及早停规则正确。源码/硬件/请求变化须记录，不静默更改阈值使结论匹配参考。

纯逻辑测试：

```bash
python3 -m unittest discover \
  -s sidp/SIDP_SOP/sop_dev/candiate_layers/tests -p 'test_*.py' -v
```

覆盖所有合法层数的 owner/源均衡约束、通信可覆盖区不计失败、成功点清零、三连败、无效容量和缺口不算失败，以及显存释放/通信量的区分。

归档后可以在没有 GPU、PyYAML 和网络的本地环境验证参考证据：

```bash
python3 sidp/SIDP_SOP/sop_dev/candiate_layers/scripts/verify_reference.py \
  --reference sidp/SIDP_SOP/sop_dev/candiate_layers/tests/qwen2_5_vl_32b_wrapper/golden
```

它核对归档文件 hash，从 trial 摘要重新确认各卡 B 区间，核对原生 B/T 配对、种子 plan、吞吐公式和停止决策。此检查不是一次新的在线测量，也不替代完整原始 trace 的核查。原始 trace、HTTP 输出与服务日志保留在归档清单指定的 `check_logs` 运行目录。
