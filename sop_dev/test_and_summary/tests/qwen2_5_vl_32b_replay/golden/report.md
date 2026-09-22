# SIDP 真实业务复核与总结

**本报告仅重算已有实验数据，没有启动服务或重新发送请求。**

本轮最高已测 SIDP 配置：**n06_single_uniform**，输出吞吐 **562.60 token/s**，较原生 **+9.52%**；整批平均耗时缩短 **8.80%**。

按当前观测吞吐保留的配置：`n06_single_uniform`。这是已测工作负载下的结果，不是全局最优或长期排名保证。

## 1. 实验规格与证据范围

- 模型：`/data00/models/Qwen2.5-VL-32B-Instruct`，dtype=`bfloat16`。
- 部署：8 张 NVIDIA H20，8 个独立 TP1/DP1/PP1 服务，round-robin router。
- 服务参数：`--mem-fraction-static 0.8 --mm-attention-backend fa3 --cuda-graph-max-bs 128`。
- 每轮：256 条相同真实多模态请求，客户端 concurrency=128；原始输入、生成参数和 EOS 不变。
- 缓存：每轮清空 radix cache 后自然命中共享 prefix；不是完全预热，也不是关闭缓存。
- SIDP：FFN，compute + DMA + Event + coord_none，原生 CUDA Graph；没有 forward 采样 hook。
- 计时：客户端请求阶段的 elapsed_s；包含服务内图像处理/prefill/decode/排队/调度/drain，排除服务启动、权重加载、capture 和客户端请求前的媒体缓存准备。
- 输出验收：runtime_only；记录 HTTP/响应与运行错误，不声称本轮逐 token 一致或完成模型质量评测。
- 本次报告证据级别：`compact`；raw JSONL 检查=False，完整 worker 日志检查=False。
- compact 重放校验冻结 manifest、summary/trial 一致性、计划哈希及实际布局；无法重新检查未附带的原始响应和完整日志。

## 2. 吞吐与 baseline 比较

合并输出吞吐 = Σ输出 token / Σelapsed_s；不使用各轮吞吐的简单平均。客户端 concurrency 不是实际 decode batch。

| 配置 | 轮数 | 平均完成秒 | 实测秒数范围 | 合并输出 token/s | 相对原生 | 成功/失败 | KV 回退 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 2 | 366.97 | 361.06–372.87 | 513.68 | +0.00% | 512/0 | 2 |
| n06_single_uniform | 2 | 334.67 | 334.25–335.08 | 562.60 | +9.52% | 512/0 | 0 |
| n06_multi_uniform | 2 | 339.18 | 338.27–340.08 | 554.81 | +8.01% | 512/0 | 0 |
| n06_single_tail | 2 | 339.23 | 337.41–341.04 | 554.46 | +7.94% | 512/0 | 0 |

![业务吞吐](figures/throughput.svg)

三套 SIDP 最高/最低吞吐相差 1.47%；baseline 前后轮吞吐相差 2.31%。保留实测排名，微小差距不作机制归因或确定优胜。
baseline 在开头、结尾各一次独立启动；各 SIDP 复用同次服务启动测两轮。范围是观测 min/max，不是置信区间。

## 3. 每轮结果

| block / trial | 完成秒 | 输出 tokens | 输出 token/s | 成功/失败 | KV 回退 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [00_baseline/r1](evidence/blocks/00_baseline/baseline/r1.results.summary.json) | 372.871 | 189378 | 507.89 | 256/0 | 1 |
| [01_n06_single_uniform/r1](evidence/blocks/01_n06_single_uniform/n06_single_uniform/r1.results.summary.json) | 335.078 | 187805 | 560.48 | 256/0 | 0 |
| [01_n06_single_uniform/r2](evidence/blocks/01_n06_single_uniform/n06_single_uniform/r2.results.summary.json) | 334.253 | 188762 | 564.73 | 256/0 | 0 |
| [02_n06_multi_uniform/r1](evidence/blocks/02_n06_multi_uniform/n06_multi_uniform/r1.results.summary.json) | 338.271 | 187884 | 555.42 | 256/0 | 0 |
| [02_n06_multi_uniform/r2](evidence/blocks/02_n06_multi_uniform/n06_multi_uniform/r2.results.summary.json) | 340.080 | 188473 | 554.20 | 256/0 | 0 |
| [03_n06_single_tail/r1](evidence/blocks/03_n06_single_tail/n06_single_tail/r1.results.summary.json) | 341.043 | 188816 | 553.64 | 256/0 | 0 |
| [03_n06_single_tail/r2](evidence/blocks/03_n06_single_tail/n06_single_tail/r2.results.summary.json) | 337.408 | 187358 | 555.29 | 256/0 | 0 |
| [04_baseline/r1](evidence/blocks/04_baseline/baseline/r1.results.summary.json) | 361.059 | 187624 | 519.65 | 256/0 | 1 |

共 2048 次请求成功，每轮输入 token 总量 3445208。逐轮输出 token 数有变化，已列出；没有把输入相同等同于生成结果逐 token 相同。

## 4. KV 容量与实际 decode 并发

数据来自服务日志中 Decode batch 的 #running-req。覆盖启动与收尾，是日志采样计数，不是逐 step 记录、时间占比或稳定最大 batch 的重新测定。模式值是最常见的采样 B；不能把各卡 B 最大值相加称为同一时刻的整组并发。

| 配置 | KV tokens/卡 | 采样 B 范围 | 最常见 B | Decode 日志数 | Graph True/False | prefix 命中 prefill batch 数 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| baseline | 50227–50227 | 1–5 | [5] | 2133 | 2133/0 | 464 |
| n06_single_uniform | 63187–63187 | 1–7 | [6] | 1716 | 1716/0 | 472 |
| n06_multi_uniform | 63187–63187 | 1–7 | [6] | 1720 | 1720/0 | 472 |
| n06_single_tail | 63187–63187 | 1–7 | [6] | 1724 | 1724/0 | 470 |

prefix 列统计 chunked prefill batch，不是请求命中率；API cached_tokens 未开启上报时，0 不能作为未命中的证据。

### baseline：逐 rank decode 观测

| rank | KV tokens | B 范围 | 最常见 B | B:日志次数 | KV 回退 |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | [50227, 50227] | 1–5 | [4] | 1:10, 2:3, 3:7, 4:178, 5:85 | 0 |
| 1 | [50227, 50227] | 1–5 | [5] | 1:8, 2:4, 3:8, 4:97, 5:155 | 0 |
| 2 | [50227, 50227] | 1–5 | [4] | 1:7, 2:2, 3:8, 4:142, 5:113 | 1 |
| 3 | [50227, 50227] | 1–5 | [5] | 1:6, 2:4, 3:3, 4:107, 5:142 | 0 |
| 4 | [50227, 50227] | 1–5 | [5] | 1:1, 2:2, 3:2, 4:110, 5:140 | 1 |
| 5 | [50227, 50227] | 1–5 | [5] | 1:3, 2:5, 4:119, 5:134 | 0 |
| 6 | [50227, 50227] | 1–5 | [5] | 1:3, 2:2, 3:4, 4:105, 5:148 | 0 |
| 7 | [50227, 50227] | 1–5 | [5] | 1:12, 2:2, 3:7, 4:61, 5:184 | 0 |

### n06_single_uniform：逐 rank decode 观测

| rank | KV tokens | B 范围 | 最常见 B | B:日志次数 | KV 回退 |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | [63187, 63187] | 1–7 | [6] | 1:11, 2:9, 3:8, 4:2, 5:17, 6:134, 7:31 | 0 |
| 1 | [63187, 63187] | 2–7 | [6] | 2:14, 3:15, 4:2, 5:38, 6:115, 7:34 | 0 |
| 2 | [63187, 63187] | 1–6 | [6] | 1:2, 2:1, 3:15, 5:48, 6:150 | 0 |
| 3 | [63187, 63187] | 1–6 | [6] | 1:3, 2:26, 3:5, 5:4, 6:179 | 0 |
| 4 | [63187, 63187] | 1–6 | [6] | 1:2, 2:24, 3:3, 4:2, 5:4, 6:177 | 0 |
| 5 | [63187, 63187] | 1–6 | [6] | 1:2, 2:22, 3:6, 4:4, 5:2, 6:183 | 0 |
| 6 | [63187, 63187] | 1–7 | [6] | 1:14, 2:4, 3:9, 4:6, 5:4, 6:160, 7:16 | 0 |
| 7 | [63187, 63187] | 2–6 | [6] | 2:2, 3:19, 4:4, 5:24, 6:160 | 0 |

### n06_multi_uniform：逐 rank decode 观测

| rank | KV tokens | B 范围 | 最常见 B | B:日志次数 | KV 回退 |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | [63187, 63187] | 1–6 | [6] | 1:1, 2:4, 3:14, 4:1, 5:47, 6:151 | 0 |
| 1 | [63187, 63187] | 1–6 | [6] | 1:1, 2:28, 3:3, 5:4, 6:177 | 0 |
| 2 | [63187, 63187] | 1–7 | [6] | 1:4, 2:12, 3:14, 4:1, 5:36, 6:128, 7:17 | 0 |
| 3 | [63187, 63187] | 1–7 | [6] | 1:13, 2:3, 3:9, 4:1, 5:23, 6:146, 7:17 | 0 |
| 4 | [63187, 63187] | 1–6 | [6] | 1:2, 2:30, 3:4, 4:1, 5:1, 6:181 | 0 |
| 5 | [63187, 63187] | 1–7 | [6] | 1:11, 2:11, 3:5, 4:5, 5:20, 6:154, 7:15 | 0 |
| 6 | [63187, 63187] | 1–7 | [6] | 1:1, 2:26, 3:3, 4:3, 5:3, 6:146, 7:34 | 0 |
| 7 | [63187, 63187] | 1–6 | [6] | 1:1, 2:4, 3:18, 4:2, 5:24, 6:160 | 0 |

### n06_single_tail：逐 rank decode 观测

| rank | KV tokens | B 范围 | 最常见 B | B:日志次数 | KV 回退 |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | [63187, 63187] | 1–6 | [6] | 1:3, 2:20, 3:10, 4:2, 5:6, 6:178 | 0 |
| 1 | [63187, 63187] | 1–6 | [6] | 1:4, 2:3, 3:10, 4:2, 5:47, 6:154 | 0 |
| 2 | [63187, 63187] | 1–7 | [6] | 1:9, 2:9, 3:14, 4:1, 5:18, 6:147, 7:16 | 0 |
| 3 | [63187, 63187] | 1–7 | [6] | 1:1, 2:19, 3:11, 4:2, 5:18, 6:126, 7:38 | 0 |
| 4 | [63187, 63187] | 1–6 | [6] | 1:4, 2:27, 3:4, 4:3, 5:1, 6:178 | 0 |
| 5 | [63187, 63187] | 1–6 | [6] | 1:3, 2:16, 3:7, 4:5, 5:20, 6:164 | 0 |
| 6 | [63187, 63187] | 1–6 | [6] | 1:3, 2:14, 3:17, 4:2, 5:8, 6:172 | 0 |
| 7 | [63187, 63187] | 1–7 | [6] | 1:3, 2:12, 3:11, 4:2, 5:5, 6:168, 7:7 | 0 |

## 5. 各方案的通信层、源 rank 与接收 buffer

**图例：C = 本地常驻 FFN；数字 = 该层 FFN 从哪个 SIDP rank 拉取。所有位置均执行模型计算，数字不是跳过计算。**

**红色数字 = recv_buffer_1（框架 slot0）；蓝色数字 = recv_buffer_2（slot1）。** 按该 rank 升序 fetch 列表的序号 j 取 j%2，与 layer ID 的奇偶无关。buffer 分配来自当前双 buffer 调度规则推导，并非从 trace 观测到的通道号。

横轴是 0–63 的层号，不是通信启动时间。首个 fetch 的数据可能在上一 forward 尾部准备；图不能用于断言各 rank 同步推进或估算实际重叠耗时。owner 层（layer_id%8==rank）恒常驻，也画成 C。

### baseline

![baseline 全部常驻](figures/layout_baseline.svg)

### n06_single_uniform

固定单源、近均匀分布。每个源仅有一个接收方，可避免多个接收方争抢同一源的出口。

![n06_single_uniform 各 rank 布局](figures/layout_n06_single_uniform.svg)

不支持图片时可读下方文本；每 8 层用空格分组，层号仍连续：

```text
rank 0: C1CCCCCC C1CCCCCC C1CCCCCC CCCCCCCC C1CCCCCC C1CCCCCC C1CCCCCC CCCCCCCC
rank 1: CC2CCCCC CC2CCCCC CC2CCCCC CCCCCCCC CC2CCCCC CC2CCCCC CC2CCCCC CCCCCCCC
rank 2: CCC3CCCC CCC3CCCC CCC3CCCC CCCCCCCC CCC3CCCC CCC3CCCC CCC3CCCC CCCCCCCC
rank 3: CCCC4CCC CCCC4CCC CCCC4CCC CCCCCCCC CCCC4CCC CCCC4CCC CCCC4CCC CCCCCCCC
rank 4: CCCCC5CC CCCCC5CC CCCCC5CC CCCCCCCC CCCCC5CC CCCCC5CC CCCCC5CC CCCCCCCC
rank 5: CCCCCC6C CCCCCC6C CCCCCC6C CCCCCCCC CCCCCC6C CCCCCC6C CCCCCC6C CCCCCCCC
rank 6: CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCCC CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCCC
rank 7: 0CCCCCCC 0CCCCCCC 0CCCCCCC CCCCCCCC 0CCCCCCC 0CCCCCCC 0CCCCCCC CCCCCCCC
```

| rank | fetch layer IDs | 源 rank 顺序 | recv buffer 顺序 | 最后 fetch 后的常驻层数 |
| ---: | --- | --- | --- | ---: |
| 0 | [1, 9, 17, 33, 41, 49] | [1, 1, 1, 1, 1, 1] | [1, 2, 1, 2, 1, 2] | 14 |
| 1 | [2, 10, 18, 34, 42, 50] | [2, 2, 2, 2, 2, 2] | [1, 2, 1, 2, 1, 2] | 13 |
| 2 | [3, 11, 19, 35, 43, 51] | [3, 3, 3, 3, 3, 3] | [1, 2, 1, 2, 1, 2] | 12 |
| 3 | [4, 12, 20, 36, 44, 52] | [4, 4, 4, 4, 4, 4] | [1, 2, 1, 2, 1, 2] | 11 |
| 4 | [5, 13, 21, 37, 45, 53] | [5, 5, 5, 5, 5, 5] | [1, 2, 1, 2, 1, 2] | 10 |
| 5 | [6, 14, 22, 38, 46, 54] | [6, 6, 6, 6, 6, 6] | [1, 2, 1, 2, 1, 2] | 9 |
| 6 | [7, 15, 23, 39, 47, 55] | [7, 7, 7, 7, 7, 7] | [1, 2, 1, 2, 1, 2] | 8 |
| 7 | [0, 8, 16, 32, 40, 48] | [0, 0, 0, 0, 0, 0] | [1, 2, 1, 2, 1, 2] | 15 |

| 源 rank | 每逻辑轮供给层数 | 不同接收方数量 |
| ---: | ---: | ---: |
| 0 | 6 | 1 |
| 1 | 6 | 1 |
| 2 | 6 | 1 |
| 3 | 6 | 1 |
| 4 | 6 | 1 |
| 5 | 6 | 1 |
| 6 | 6 | 1 |
| 7 | 6 | 1 |

逻辑轮表示每个接收 rank 各完成一次 forward；独立服务速度不同，不等于固定时间内实测出口流量。源/目标 HBM、同时收发等竞争不能由布局图排除。

[完整可执行 plan](plans/n06_single_uniform.json)

### n06_multi_uniform

近均匀分布，按 fetch 顺序轮换源。逻辑一轮总供给量均衡，但同一源会被多个接收方使用，异步进度下仍可能争用。

![n06_multi_uniform 各 rank 布局](figures/layout_n06_multi_uniform.svg)

不支持图片时可读下方文本；每 8 层用空格分组，层号仍连续：

```text
rank 0: C1CCCCCC CC2CCCCC CCC3CCCC CCCCCCCC CCCC4CCC CCCCC5CC CCCCCC6C CCCCCCCC
rank 1: CC2CCCCC CCC3CCCC CCCC4CCC CCCCCCCC CCCCC5CC CCCCCC6C CCCCCCC7 CCCCCCCC
rank 2: CCC3CCCC CCCC4CCC CCCCC5CC CCCCCCCC CCCCCC6C CCCCCCC7 0CCCCCCC CCCCCCCC
rank 3: CCCC4CCC CCCCC5CC CCCCCC6C CCCCCCCC CCCCCCC7 0CCCCCCC C1CCCCCC CCCCCCCC
rank 4: CCCCC5CC CCCCCC6C CCCCCCC7 CCCCCCCC 0CCCCCCC C1CCCCCC CC2CCCCC CCCCCCCC
rank 5: CCCCCC6C CCCCCCC7 0CCCCCCC CCCCCCCC C1CCCCCC CC2CCCCC CCC3CCCC CCCCCCCC
rank 6: CCCCCCC7 0CCCCCCC C1CCCCCC CCCCCCCC CC2CCCCC CCC3CCCC CCCC4CCC CCCCCCCC
rank 7: 0CCCCCCC C1CCCCCC CC2CCCCC CCCCCCCC CCC3CCCC CCCC4CCC CCCCC5CC CCCCCCCC
```

| rank | fetch layer IDs | 源 rank 顺序 | recv buffer 顺序 | 最后 fetch 后的常驻层数 |
| ---: | --- | --- | --- | ---: |
| 0 | [1, 10, 19, 36, 45, 54] | [1, 2, 3, 4, 5, 6] | [1, 2, 1, 2, 1, 2] | 9 |
| 1 | [2, 11, 20, 37, 46, 55] | [2, 3, 4, 5, 6, 7] | [1, 2, 1, 2, 1, 2] | 8 |
| 2 | [3, 12, 21, 38, 47, 48] | [3, 4, 5, 6, 7, 0] | [1, 2, 1, 2, 1, 2] | 15 |
| 3 | [4, 13, 22, 39, 40, 49] | [4, 5, 6, 7, 0, 1] | [1, 2, 1, 2, 1, 2] | 14 |
| 4 | [5, 14, 23, 32, 41, 50] | [5, 6, 7, 0, 1, 2] | [1, 2, 1, 2, 1, 2] | 13 |
| 5 | [6, 15, 16, 33, 42, 51] | [6, 7, 0, 1, 2, 3] | [1, 2, 1, 2, 1, 2] | 12 |
| 6 | [7, 8, 17, 34, 43, 52] | [7, 0, 1, 2, 3, 4] | [1, 2, 1, 2, 1, 2] | 11 |
| 7 | [0, 9, 18, 35, 44, 53] | [0, 1, 2, 3, 4, 5] | [1, 2, 1, 2, 1, 2] | 10 |

| 源 rank | 每逻辑轮供给层数 | 不同接收方数量 |
| ---: | ---: | ---: |
| 0 | 6 | 6 |
| 1 | 6 | 6 |
| 2 | 6 | 6 |
| 3 | 6 | 6 |
| 4 | 6 | 6 |
| 5 | 6 | 6 |
| 6 | 6 | 6 |
| 7 | 6 | 6 |

逻辑轮表示每个接收 rank 各完成一次 forward；独立服务速度不同，不等于固定时间内实测出口流量。源/目标 HBM、同时收发等竞争不能由布局图排除。

[完整可执行 plan](plans/n06_multi_uniform.json)

### n06_single_tail

固定单源，后续 fetch 层更靠前，尾部留出更多计算层；前段窗口相应缩短。

![n06_single_tail 各 rank 布局](figures/layout_n06_single_tail.svg)

不支持图片时可读下方文本；每 8 层用空格分组，层号仍连续：

```text
rank 0: C1CCCCCC C1CCCCCC C1CCCCCC C1CCCCCC C1CCCCCC C1CCCCCC CCCCCCCC CCCCCCCC
rank 1: CC2CCCCC CC2CCCCC CC2CCCCC CC2CCCCC CC2CCCCC CC2CCCCC CCCCCCCC CCCCCCCC
rank 2: CCC3CCCC CCC3CCCC CCC3CCCC CCC3CCCC CCC3CCCC CCC3CCCC CCCCCCCC CCCCCCCC
rank 3: CCCC4CCC CCCC4CCC CCCC4CCC CCCC4CCC CCCC4CCC CCCC4CCC CCCCCCCC CCCCCCCC
rank 4: CCCCC5CC CCCCC5CC CCCCC5CC CCCCC5CC CCCCC5CC CCCCC5CC CCCCCCCC CCCCCCCC
rank 5: CCCCCC6C CCCCCC6C CCCCCC6C CCCCCC6C CCCCCC6C CCCCCC6C CCCCCCCC CCCCCCCC
rank 6: CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCC7 CCCCCCCC CCCCCCCC
rank 7: 0CCCCCCC 0CCCCCCC 0CCCCCCC 0CCCCCCC 0CCCCCCC 0CCCCCCC CCCCCCCC CCCCCCCC
```

| rank | fetch layer IDs | 源 rank 顺序 | recv buffer 顺序 | 最后 fetch 后的常驻层数 |
| ---: | --- | --- | --- | ---: |
| 0 | [1, 9, 17, 25, 33, 41] | [1, 1, 1, 1, 1, 1] | [1, 2, 1, 2, 1, 2] | 22 |
| 1 | [2, 10, 18, 26, 34, 42] | [2, 2, 2, 2, 2, 2] | [1, 2, 1, 2, 1, 2] | 21 |
| 2 | [3, 11, 19, 27, 35, 43] | [3, 3, 3, 3, 3, 3] | [1, 2, 1, 2, 1, 2] | 20 |
| 3 | [4, 12, 20, 28, 36, 44] | [4, 4, 4, 4, 4, 4] | [1, 2, 1, 2, 1, 2] | 19 |
| 4 | [5, 13, 21, 29, 37, 45] | [5, 5, 5, 5, 5, 5] | [1, 2, 1, 2, 1, 2] | 18 |
| 5 | [6, 14, 22, 30, 38, 46] | [6, 6, 6, 6, 6, 6] | [1, 2, 1, 2, 1, 2] | 17 |
| 6 | [7, 15, 23, 31, 39, 47] | [7, 7, 7, 7, 7, 7] | [1, 2, 1, 2, 1, 2] | 16 |
| 7 | [0, 8, 16, 24, 32, 40] | [0, 0, 0, 0, 0, 0] | [1, 2, 1, 2, 1, 2] | 23 |

| 源 rank | 每逻辑轮供给层数 | 不同接收方数量 |
| ---: | ---: | ---: |
| 0 | 6 | 1 |
| 1 | 6 | 1 |
| 2 | 6 | 1 |
| 3 | 6 | 1 |
| 4 | 6 | 1 |
| 5 | 6 | 1 |
| 6 | 6 | 1 |
| 7 | 6 | 1 |

逻辑轮表示每个接收 rank 各完成一次 forward；独立服务速度不同，不等于固定时间内实测出口流量。源/目标 HBM、同时收发等竞争不能由布局图排除。

[完整可执行 plan](plans/n06_single_tail.json)

## 6. 交付与结论边界

- 上游 decode 排名：`n06_single_tail → n06_single_uniform → n06_multi_uniform`。
- 本轮业务排名：`n06_single_uniform → n06_multi_uniform → n06_single_tail`；不用上游文件名前缀推断业务排名。
- 业务输出吞吐不能与 distribution_opt 的匹配后 decode forward 吞吐混用。
- KV 回退已计入完整业务耗时；有回退的配置不能标成无回退稳定运行。
- 所有候选均与 best3 原文件及运行时 resolved layout 核对；owner 恒常驻。
- 原始实验结束时全部服务组已清理。报告重放没有启动或停止任何 GPU 进程。
- 不覆盖历史 golden，不按期望收益改结果；无收益时保留 baseline。

[结构化标准报告](summary.json) · [布局数据与流量矩阵](layouts.json) · [冻结证据清单](evidence/manifest.json)
