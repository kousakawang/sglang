# 交给 Agent 的启动 prompt

先复制并填写 [任务配置模板](task_config.template.yaml)，或修改 [直接执行示例](examples/qwen2_5_vl.direct.yaml) / [wrapper 示例](examples/qwen2_5_vl.wrapper.yaml)。随后只需发送下面的 prompt，替换配置路径；模型、执行方式和预算都由配置提供。

```text
请读取任务配置 <填写配置文件路径>，以及
sidp/SIDP_SOP/sop_dev/step1/README.md 和
sidp/SIDP_SOP/sop_dev/step1/sidp-decode-step1/SKILL.md，
按配置执行 SIDP SOP Step 0/1，产出当前容量内的 batch-size / decode 数据、曲线和提前退出判断。
开始时告知 run_id 和产物位置，结束时给出报告链接及服务状态；完成 Step 1 后停止。
```

配置路径必须能被 Agent 读取；Agent 不在工作区根目录时，文档路径也应改为可访问的路径。不要在 prompt 中再次复制配置参数。配置由 Agent 读取并转换为工具调用，现有 CLI 没有 `--config` 参数。
