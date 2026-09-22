# SIDP requester-context IPC 修复与整组回归

当前实测结论见 [修复报告](report.md)：显存差额已完整回收；混合请求有两处严格文本比较失败，受控重放一致。失败记录和旧 golden 均保留，尚未进入下一阶段。

修复默认的 `identity + compute + DMA + Event + coord_none` 路径。Owner 直接导出 Driver IPC allocation handle、offset 和布局；接收端只在本卡当前 context 打开，使用指针执行 DMA。不再导出 PyTorch `_share_cuda_()` consumer 引用，也不重建源卡 Tensor、不对全体 peer 调用 `cudaDeviceEnablePeerAccess`。

框架按 `(source ordinal, handle)` 去重导入 allocation，检查 shape/dtype/字节数/offset 边界。Owner 权重及接收端映射保留到服务结束，供 eager 和原生 CUDA Graph 复用；正常 Python 退出时先同步本卡再关闭映射，强制进程退出由驱动回收。服务运行期间不关闭或重开映射，不增加 forward 内的 host 投票或 barrier。关闭后不可再 replay；读端结束前源进程及源权重必须存活。

SM、flag、动态调度、协调模式和非 identity codec 保留原路径；本次回归不代表这些路径已消除额外 context。新的权重描述使用 wire version 4，同组服务必须一起更新和重启。没有新增用户启动参数。

## 实测入口

[verify_service_group.py](verify_service_group.py) 复用现有 adaptation runner 的 baseline、spread8、tail8、spread16；每种部署均为 8 个独立服务，router 回放相同的 16 条原始多模态请求。测试保留 `temperature=0`、EOS、Graph、输入及原压力。每轮保存最终 KV 容量、完整输出、总耗时、Graph/plan 日志和不初始化 CUDA 的 NVML 快照。

只停止 `--previous-run` 中登记且 PID 启动时间仍匹配的本任务进程；最后保留 spread16 服务。异常会停止本次登记的服务，保留证据。使用新目录，不覆盖半途运行。wrapper 中断时先检查运行状态，不能直接重复提交。

在工作区根目录执行（Agent 已在远端时将 `PYTHON` 改为 `python3`）：

```bash
PYTHON=/Users/bytedance/Desktop/remote_dev_workspace_codex_TRAE/remote_bin/python
"$PYTHON" sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/fix/verify_service_group.py \
  --config sidp/SIDP_SOP/sop_dev/sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/task_config.yaml \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --previous-run check_logs/qwen_sidp_adaptation_v1 \
  --run-dir check_logs/qwen_sidp_ipc_fix_new \
  --sglang-base-commit 8f275f995edfc96990a40522f0a7d7464e2b611c \
  --sync-files sidp/SIDP_SOP/sop_dev/step1/tests/qwen2_5_vl_32b_wrapper/task_config.yaml run_test.py
```

再次复现时将 `--previous-run` 改为当前待替换的本任务运行目录；base commit 按实际 checkout 填写。间接依赖的 `run_jsonl_chat_batch.py` 使用远端现有版本，脚本记录其 hash。

单元回归在 GPU 环境（无需空闲 GPU）执行：

```bash
"$PYTHON" -c 'import sys; sys.path.insert(0,"sglang/python"); import pytest; raise SystemExit(pytest.main(["-q","sglang/test/registered/unit/layers/sidp/test_raw_weight_ipc.py","sglang/test/registered/unit/layers/sidp/test_fixed_dma_flag_backend.py","sglang/test/registered/unit/layers/sidp/test_scheduler.py"]))'
```

新测试检查 allocation 去重、offset、非法布局拒绝、requester context 不匹配及关闭幂等。旧 flag 单元用例补齐了 `coord_mode=False` fixture；没有修改 flag 生产实现。

验收以完整模型的 KV 增量和输出为准；NVML 的 PID 显存不能简单当作权重或 KV 字节。总耗时包含 prefill，是适配回归而非 decode 收益实验；本次压力下每服务实际 decode B=1，增大 batch 的收益仍需下一阶段实测。

## 单条请求的受控重放

`replay_request.py` 用相同原生/tail8 配置，在每个独立服务上直接重放 index=11，每种部署两轮、每轮先 flush_cache。它是定位上述差异的诊断，不替代 router 混合工作负载验收，也不改写 `evaluation_readiness.json`。执行前确认原测试组已停止；脚本退出时停止自己登记的服务。

```bash
"$PYTHON" sidp/SIDP_SOP/sop_dev/info_collect/investigations/kv_gap/fix/replay_request.py \
  --config sidp/SIDP_SOP/sop_dev/sidp_adaptation/tests/qwen2_5_vl_32b_wrapper/task_config.yaml \
  --runner sidp/SIDP_SOP/sop_dev/sidp_adaptation/scripts/run_case.py \
  --run-dir check_logs/qwen_sidp_ipc_replay_new \
  --sync-files sidp/SIDP_SOP/sop_dev/step1/tests/qwen2_5_vl_32b_wrapper/task_config.yaml run_test.py
```
