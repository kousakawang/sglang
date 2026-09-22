# 启动 info_collect

```text
请读取 <任务配置 YAML 路径> 和 sidp/SIDP_SOP/sop_dev/info_collect/README.md，
按配置完成 SIDP 前置信息采集，在新的运行目录生成全部 products。
带宽采集属于本阶段必需项：按 bandwidth 配置实测或校验复用记录，
生成 bandwidth.json 和报告带宽章节；缺失或与目标环境不匹配时不能宣告信息就绪。
有 golden 时执行完整精确比较，交付报告位置、比较结果及未获取项；不要覆盖 golden。
完成 info_collect 后停止，不开展容量实测或分布搜索。
```
