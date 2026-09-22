# 当前 Step 1 案例的启动文本

在当前工作区的 Agent 会话中，直接发送以下文本，无需替换配置参数：

```text
请读取任务配置：
/Users/bytedance/Desktop/2026D/monndaisyuu/certain_direction_research/gemma4_offline/tt_test/sidp/SIDP_SOP/sop_dev/step1/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
以及配置中 agent_workdir 下的：
sidp/SIDP_SOP/sop_dev/step1/README.md
sidp/SIDP_SOP/sop_dev/step1/sidp-decode-step1/SKILL.md
按配置实际执行 SIDP SOP Step 0/1，产出本次 batch-size / decode 数据、曲线和提前退出判断。
开始时告知新 run_id 和产物位置，结束时给出报告链接及服务状态；完成 Step 1 后停止。
```

环境准备和产物位置见 [案例说明](README.md)。
