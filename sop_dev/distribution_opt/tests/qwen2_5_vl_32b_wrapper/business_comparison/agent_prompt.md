阅读本目录的 README.md 和 task_config.yaml，使用 distribution_opt 已冻结的三套完整 plan，与 8 个原生独立服务进行真实多模态请求吞吐比较。

按配置经 wrapper 执行 compare_candidates.py。先确认 GPU 空闲，然后使用新的 check_logs 运行目录；保留 router、原始生成参数、原生 CUDA Graph 和 radix cache。不要开启 forward 采样 hook。每轮清空各服务缓存后让 prefix 自然命中，baseline 在开头和结尾分别重测。

报告每轮请求完成时间、输出 token/s、输出 token 总量、成功/失败数量、每卡 KV 容量、日志中的 batch 分布及 KV 回退。区分业务吞吐与前一阶段 decode forward 指标；若收益小于波动或没有收益，如实结论。沿用 runtime_only 输出验收，不声称逐 token 一致。

结束后确认本次登记的服务已退出，保留配置、实际命令、plan/源码/输入哈希、客户端原始结果、服务日志与汇总报告。不要覆盖 distribution_opt 原有 golden。
