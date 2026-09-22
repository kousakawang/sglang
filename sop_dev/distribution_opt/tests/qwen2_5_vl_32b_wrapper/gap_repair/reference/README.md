# n06_multi_uniform 间距调整独立实验

本目录是一次临时 A/B 实验，不属于正式 SOP 的修改。协议见 [protocol.md](protocol.md)，原版和调整版 JSON 在 [inputs](inputs)。

只有 rank 2、3、5、6 的 6 个位置改变，移动幅度均为 8 层，保留 owner 序列、每个 fetch 的 buffer、首尾位置、每卡 fetch 层数和源流量矩阵。目标是检查减少局部拥挤的实际效果，而不是先假定相邻 fetch 必然阻塞。

## 产物

- `products/report.md`：实测比较、逐轮数据、容量核对和布局图。
- `products/summary.json`：完整数值结果与逐物理 rank 的诊断。
- `products/geometry.json`：布局与间距，`products/figures/`：带 buffer 颜色的 C/源 rank 图。
- `runs/{00_A,01_B,02_B,03_A}/`：每轮独立启动产生的原始日志、请求响应、summary、Event trace 和清理记录。
- `environment.json`、`executed_sources/`：实际执行环境及源码快照。
- `inputs/protected_sources.json`：实验前的原 SOP 与关键框架文件哈希，离线分析核对未修改。

## 执行

需要 8 张空闲 H20，以及当前已适配 SIDP 的远端仓库、模型、输入数据和媒体缓存。普通本地远端 agent 可直接用 `python3`；本次通过下方 wrapper 执行。不要在已存在 `execution.json` 的目录重跑：先复制本目录的 `inputs/`、`tools/` 和 `protocol.md` 到一个新的 `check_logs/<experiment>/`，并将命令中的实验目录改为新路径。不要复制原始运行结果。

本次实际命令（从仓库工作目录执行）：

```bash
/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python \
  check_logs/qwen_multi_gap_ab_20260918_v1/tools/run_ab.py \
  --config check_logs/qwen_multi_gap_ab_20260918_v1/inputs/config.json \
  --experiment-dir check_logs/qwen_multi_gap_ab_20260918_v1 \
  --distribution-run sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_run.py \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --probe sidp/SIDP_SOP/sop_dev/candiate_layers/scripts/capacity_probe.py \
  --sync-files sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_core.py \
    run_test.py \
    check_logs/qwen_multi_gap_ab_20260918_v1/inputs/n06_multi_uniform.json \
    check_logs/qwen_multi_gap_ab_20260918_v1/inputs/n06_multi_gap_repaired.json
```

驱动器只在当前进程内关闭原测量器的 baseline/top3 报告调用，复用其启动、请求、采样、布局验收和 PID 身份清理逻辑，没有编辑原脚本。四轮独立启动，顺序 ABBA；每轮 96 请求、concurrency=80，其他配置相同。请求/采样验收失败会停止继续测试。连接中断后须检查 `execution.json` 和已有服务状态，不可盲目重复提交。

运行完成、wrapper 拉回证据后，在本地生成报告：

```bash
python3 -B check_logs/qwen_multi_gap_ab_20260918_v1/tools/analyze_ab.py
```

只核对 JSON 与生成布局图，不访问 GPU：

```bash
python3 -B check_logs/qwen_multi_gap_ab_20260918_v1/tools/analyze_ab.py --geometry-only
```

修复方案由上述分析脚本独立复核：固定首尾及 owner 序列，要求相邻层号差至少 9，依次最小化改变的位置数量、移动距离总和和间距平方和。参数在实测前固定，测试后不按结果调 plan。
