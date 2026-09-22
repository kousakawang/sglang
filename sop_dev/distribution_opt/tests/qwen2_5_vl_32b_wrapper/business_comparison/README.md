# 三套候选与原生服务的业务比较

> 本步骤现已独立到 [test_and_summary](../../../../test_and_summary/README.md)。新任务使用该目录的 prompt、配置、run_business.py 和标准报告工具；本目录及 reference 保留原始实验记录。旧 compare_candidates.py 是兼容入口，wrapper 新执行还需显式同步 test_and_summary/scripts/run_business.py 与 business_core.py。下面命令是原轮次执行记录，不代表新步骤的推荐入口。

这是分布搜索后的首轮真实请求比较，使用已冻结的 6 层 `single_tail`、`single_uniform`、`multi_uniform`。每套配置都使用全部 8 张 H20，启动 8 个独立 TP1/DP1/PP1 服务，并经同一个 round-robin router 发送请求。

准备好 [task_config.yaml](task_config.yaml) 中的模型、真实请求和执行环境，向 Agent 提交 [agent_prompt.md](agent_prompt.md) 即可。直接在远端运行时，将 `execution.mode` 改为 `direct` 并填写当地路径；wrapper 仅是本 testcase 的传输方式。

本次参数：输入文件前 256 条真实多模态请求，concurrency=128。原始 EOS、请求内容及生成参数不变；每轮清空 radix cache 后自然命中 prefix。每套 SIDP 重复两次，原生 baseline 在开头和结尾各一次。这样可以检查明显的时间漂移，但不是大量独立重复实验。

主要指标是客户端 summary 的 `elapsed_s` 和 `usage.output_tokens_per_second`，包含预填充、图像处理、排队及最后请求完成的等待；不包含服务启动、模型加载和 graph capture。另存客户端进程墙钟时间作为核查。**没有安装 forward hook，因此本轮不会产生纯 decode CUDA 耗时或匹配后的 decode 分数。** 正常服务日志只用于 batch/Graph/KV 回退诊断。

已核对实际执行的 `run_jsonl_chat_batch.py`：计时器位于客户端媒体缓存检查/下载之后、线程池发请求之前，到全部请求处理完成后结束。因此这是服务请求阶段的端到端吞吐；服务内视频/图像处理包含在内，客户端预下载媒体不包含在内。

主要均值采用两轮合并的 `sum(output_tokens)/sum(elapsed_s)`，同时保留每轮数值及总输出长度。KV 回退不抹掉业务计时，但必须醒目标出，不能声称该配置无回退。输出验证沿用 `runtime_only`：HTTP 成功、响应结构正常、无运行时错误；不以旧模型文本质量或逐 token 一致作为本轮性能门槛。

## 执行

在工作区根目录执行。`PYTHON` 可以是 GPU 环境的 Python，或配置中指定的 wrapper：

```bash
PYTHON sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/compare_candidates.py preflight \
  --run-dir check_logs/<fresh_run_id> \
  --sync-files sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_core.py

PYTHON sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/compare_candidates.py run \
  --config sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/business_comparison/task_config.yaml \
  --run-dir check_logs/<fresh_run_id> \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --sync-files sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/distribution_core.py run_test.py \
    sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products/top3/1_n06_single_tail.json \
    sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products/top3/2_n06_single_uniform.json \
    sidp/SIDP_SOP/sop_dev/distribution_opt/tests/qwen2_5_vl_32b_wrapper/golden/products/top3/3_n06_multi_uniform.json
```

用 `status --run-dir <run>` 查看进度，`report --run-dir <run>` 从已有结果重建 comparison.json。连接中断时先查 status 和进程状态；`run` 拒绝复用已有目录，不要将网络失败理解为实验没有提交。需要中止时用 `stop --run-dir <run> --runner <run_case.py>`，它只处理本次登记且 PID/start_ticks 匹配的进程。

全部完成并取回原始证据后，使用本地 Python 执行 `sidp/SIDP_SOP/sop_dev/distribution_opt/scripts/report_comparison.py --run-dir <run>`，核对原始结果哈希、请求索引/usage 算术、实际部署与清理记录，生成 `report.md`、`verified_summary.json` 和 `comparison.svg`。该分析不需要 GPU 或 PyYAML。

## 检查产物

本次真实运行目录是 `check_logs/qwen_candidates_vs_baseline_v1`：

- `report.md` / `comparison.svg`：完整结论与图；`comparison.json`：每轮和聚合数值。
- `config.json` / `task_config.yaml` / `environment.json`：配置、输入及源码/plan 哈希。
- `plans/`：实际使用的三个完整 JSON，按配置明确文件路径，不通过 glob 推断名次。
- `blocks/<序号_配置>/<配置>/`：实际启动命令、server_info、resolved_layouts、客户端结果与 summary、服务日志。
- 每个 block 的 `cleanup.json` 和最终 `progress.json`：服务退出与实验完成状态。

本目录的 `reference/` 保存本轮报告和紧凑证据；原有 distribution_opt golden 不变。复现不要求绝对吞吐或微小名次不变，应核对工作负载、部署、指标和结论边界一致。
