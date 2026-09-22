# 复制到新 Agent 任务

```text
请读取：
sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/task_config.yaml
sidp/SIDP_SOP/sop_dev/info_collect/README.md
sidp/SIDP_SOP/sop_dev/info_collect/tests/qwen2_5_vl_32b_wrapper/README.md
完成 Qwen2.5-VL-32B 的 info_collect，在新的 check_logs 目录生成产物，
按 bandwidth.mode=frozen_replay 和 testcase README 用冻结 DMA 输入生成
bandwidth.json 与报告带宽章节；带宽是本阶段必需项。
与 testcase 的 golden 逐文件、逐字节比较并交付结果。
必须重新采集/计算产品；不要复制或修改 golden，不开展下一阶段实验。
代码版本不匹配时停止完整采集并如实报告；不能用归档报告组合代替采集成功。
```

从仓库工作区根目录启动；换运行环境时先修改 YAML 的执行方式与路径。
