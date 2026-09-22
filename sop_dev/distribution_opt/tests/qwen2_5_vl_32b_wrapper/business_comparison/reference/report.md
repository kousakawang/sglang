# 三套 SIDP 候选与原生 8 服务：真实请求比较

Qwen2.5-VL-32B-Instruct BF16，8×H20，每卡一个 TP1/DP1/PP1 服务，round-robin router。
服务附加参数：`--mem-fraction-static 0.8 --mm-attention-backend fa3 --cuda-graph-max-bs 128`；结果对应这套显存/服务配置。
每轮相同的 256 条真实多模态请求，concurrency=128。原始生成参数/EOS 不变，radix cache 每轮清空后自然命中。
三套 SIDP 使用 compute + DMA + Event + coord_none 和原生 CUDA Graph；无 forward 采样 hook。

## 主要结果

| 配置 | 平均完成秒 | 两轮秒数范围 | 合并输出 token/s | 相对原生 | KV 回退 |
|---|---:|---:|---:|---:|---:|
| baseline | 366.97 | 361.06–372.87 | 513.68 | +0.00% | 2 |
| n06_single_uniform | 334.67 | 334.25–335.08 | 562.60 | +9.52% | 0 |
| n06_multi_uniform | 339.18 | 338.27–340.08 | 554.81 | +8.01% | 0 |
| n06_single_tail | 339.23 | 337.41–341.04 | 554.46 | +7.94% | 0 |

按两轮合并输出吞吐，本轮最高为 **n06_single_uniform**：相对原生 +9.52%，整批请求平均完成时间缩短 8.80%。
较快的单轮 baseline 为 519.65 token/s；最慢的 SIDP 单轮仍为 553.64 token/s。三套方案本次均有正收益，收益方向不依赖选择较慢的 baseline 作为参照。
三套 plan 的最高/最低合并吞吐相差 1.47%，而前后 baseline 自身相差 2.31%。因此保留本轮观测排名，不将小幅布局差距归因于单一机制，也不把两轮结果当作高置信度的长期排序；multi_uniform 与 single_tail 基本并列。
这些是服务请求阶段的端到端观测，包含服务内多模态处理、prefill、CPU 调度、排队及 drain；不包含服务启动/权重加载/Graph capture，以及客户端在发请求前进行的媒体缓存检查/下载。不能与上一阶段的约 16% decode forward 提升互换。
合并吞吐 = 两轮总输出 token / 两轮总 elapsed_s；时间使用真实客户端 summary，客户端进程外围墙钟另存于 trial.json。

![实际请求输出吞吐](comparison.svg)

## 每轮原始数值

| 执行 block | 轮 | 完成秒 | 输出 tokens | 输出 token/s | 成功/失败 | 回退 |
|---|---|---:|---:|---:|---:|---:|
| [00_baseline](blocks/00_baseline/baseline/r1.results.summary.json) | r1 | 372.871 | 189378 | 507.89 | 256/0 | 1 |
| [01_n06_single_uniform](blocks/01_n06_single_uniform/n06_single_uniform/r1.results.summary.json) | r1 | 335.078 | 187805 | 560.48 | 256/0 | 0 |
| [01_n06_single_uniform](blocks/01_n06_single_uniform/n06_single_uniform/r2.results.summary.json) | r2 | 334.253 | 188762 | 564.73 | 256/0 | 0 |
| [02_n06_multi_uniform](blocks/02_n06_multi_uniform/n06_multi_uniform/r1.results.summary.json) | r1 | 338.271 | 187884 | 555.42 | 256/0 | 0 |
| [02_n06_multi_uniform](blocks/02_n06_multi_uniform/n06_multi_uniform/r2.results.summary.json) | r2 | 340.080 | 188473 | 554.20 | 256/0 | 0 |
| [03_n06_single_tail](blocks/03_n06_single_tail/n06_single_tail/r1.results.summary.json) | r1 | 341.043 | 188816 | 553.64 | 256/0 | 0 |
| [03_n06_single_tail](blocks/03_n06_single_tail/n06_single_tail/r2.results.summary.json) | r2 | 337.408 | 187358 | 555.29 | 256/0 | 0 |
| [04_baseline](blocks/04_baseline/baseline/r1.results.summary.json) | r1 | 361.059 | 187624 | 519.65 | 256/0 | 1 |

## 容量与运行证据

| 配置 | KV tokens/卡 | 日志采样 B 范围 | Graph True / False 日志数 | 有 prefix 命中的 prefill batch |
|---|---:|---:|---:|---:|
| baseline | 50227–50227 | 1–5 | 2133/0 | 464 |
| n06_single_uniform | 63187–63187 | 1–7 | 1716/0 | 472 |
| n06_multi_uniform | 63187–63187 | 1–7 | 1720/0 | 472 |
| n06_single_tail | 63187–63187 | 1–7 | 1724/0 | 470 |

共 2048 次请求成功；每轮输入 token 总量均为 3445208，逐请求 prompt token 数亦一致。router 每轮每服务成功请求数范围为 32–32。实际 plan 已通过 resolved layout 校验，三套 JSON 的 SHA 与冻结输入一致。所有服务组测试结束后均检查 8 张 GPU 上没有残留计算进程。
日志 B 包括启动/收尾阶段，采样不是逐步观测，不能当作稳定最大 batch 的重新测定。prefix 数是 chunked prefill batch 次数，不是请求命中率；API cached_tokens 未开启上报，不能据其 0 判断 radix 未命中。

## 结论边界

- baseline 在开头与结尾分别启动并各测一轮；各 SIDP 只启动一次，复用服务测两轮。范围是实测 min/max，不是置信区间；不能用大量请求数替代独立实验次数。
- 两轮范围重叠或均值接近时，不据小差异宣称确定优胜。输入相同、生成参数相同并不保证动态 batch 下逐 token 输出一致，因此同时报告输出长度和完成时间。
- 本轮沿用 runtime_only：HTTP/响应结构/运行时检查通过；未重新执行输出质量评测，不声称逐 token 一致。
- 如果发生 KV 回退，完整业务吞吐仍保留，但该配置不能标成无回退稳定运行。本轮没有通过修改 EOS、限制输出或丢弃慢请求提高成绩。
- 本轮只比较已选三套 6 层 plan，未探索新层数或重新调优调度参数。

[结构化汇总](verified_summary.json) · [配置](task_config.yaml) · [原始聚合](comparison.json) · [环境及输入哈希](environment.json)
