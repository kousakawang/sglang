# 启动 SIDP 模型适配任务

先填写 [任务配置](task_config.template.yaml)，然后发送：

```text
请读取适配任务配置 <配置文件路径>，以及
sidp/SIDP_SOP/sop_dev/sidp_adaptation/README.md。
按约定完成目标模型 FFN 的 SIDP 适配和三类端到端验证。
SIDP 与 baseline 均部署完整的 N 个独立服务，通过相同 sglang-router 比较。
产出实际 plan、输出与耗时对比、逐卡 KV cache 增量及评测就绪报告。
完成适配验证后停止；服务收尾与产物位置按配置执行。
```

Agent 不在工作区根目录时，使用可访问的文档路径。配置中的执行方式可以是直接执行或自定义入口（如 wrapper）；无需在 prompt 中复制环境参数。
