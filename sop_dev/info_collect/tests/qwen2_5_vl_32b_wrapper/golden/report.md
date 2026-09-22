<!-- dma-calibration-notice:begin -->
> 版本说明：下面的容量正文是 IPC 修复前的历史快照；末尾「DMA 带宽实测补充」使用修复后的 raw IPC 路径，于 2026-09-17 单独测量。旧正文中“尚未归因”“有效带宽不是必需项”等表述保留为历史记录。约 2.24 GiB/卡的容量差额已在独立修复实验中回收，详见 `info_collect/investigations/kv_gap/fix/report.md`；本次只追加带宽证据，没有重新采集容量或运行模型推理，不能将旧 KV 数值当作修复后的容量。
<!-- dma-calibration-notice:end -->

# Qwen2.5-VL-32B info_collect

信息已收集，可进入容量实测。结构化产物来自本次读取的模型/输入/代码/硬件，以及固定的历史实验观测；没有新跑推理。

- 64 层 BF16 decoder FFN，每层 849,346,560 bytes（0.791016 GiB）；每个非空合法 plan 使用两个接收 slots。
- GQA 单一 full-attention KV pool，每 token 262,144 bytes；page=1，无 SWA/Mamba。
- 八个独立 TP1/DP1/PP1 服务，compute + DMA + Event、coord_none；owner L%8，owner 常驻，fetch 数为偶数。
- 原生 Step1 不提前退出，原因是缺少可重复饱和证据，不代表已证明增大 batch 有收益。

| 方案 | 每卡 fetch | 每卡接收 GiB/forward | 两个 buffer GiB | 结构净节省 GiB | 实测每卡 KV tokens | 实测 KV 增量 GiB |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.000000 | 0.000000 | 0.000000 | 50,227–50,227 | 0.000000–0.000000 |
| plan_a_spread8 | 8 | 6.328125 | 1.582031 | 4.746094 | 60,495–60,511 | 2.506836–2.510742 |
| plan_b_tail8 | 8 | 6.328125 | 1.582031 | 4.746094 | 60,495–60,495 | 2.506836–2.506836 |
| plan_c_spread16 | 16 | 12.656250 | 1.582031 | 11.074219 | 86,415–86,431 | 8.834961–8.838867 |

结构净节省与实测 KV 增量不相等，差额保存在 plan_inventory.json；原因尚未逐项归因，容量实验优先使用实测 KV。
A 的 owner 0 为 rank 1–7 提供全部所选 8 层；逻辑上每接收方各跑一次 forward 时，该源出向合计 44.296875 GiB。独立服务实际步速不一致，不能把它解释成源卡每个自身 forward 的发送量。

## 工作负载与容量口径

16 条原始视频请求：prompt tokens {'min': 12167, 'p50': 13607, 'p90': 14376, 'max': 14596}；video tokens {'min': 5814, 'p50': 5814, 'p90': 6460, 'max': 6460}。
使用真实响应 usage，包含多模态展开；保留 temperature=0、max_completion_tokens=2048 和 EOS。逻辑 prompt tokens 不等于考虑前缀共享后的新增物理 KV。
原生 Step1 的该负载边界为实际 B=5；适配验收三组 SIDP 仅覆盖 B=1。现有 request 上限 2048，Graph 最大 B=128。
capacity_estimates.json 给出固定总上下文、无前缀共享的 KV-only batch 预算和 Graph padding 档位，全部需要后续实测，不将它们当作稳定 batch 上限。

## 精度、来源与未完成项

weight_inventory.json 来自真实 safetensors header，融合 gate/up 的运行时形状由已核对且固定 hash 的 BF16 TP1 loader 推导；没有伪称读取了服务内部 tensor 对象或逐字节校验权重内容。
plan_inventory.json 复用已完成实验的 KV 容量、实际布局和内存报告；报告中的 GB 内存日志按代码实际的 GiB 解释，三位小数值保留其原精度。
provenance.json 固定输入、代码、模型 header 和版本指纹。完整产品逐文件字节比较；采集时间、临时目录、进程存活与当前空闲显存不进入确定性产品。
仍需后续取得：SIDP 大 batch 稳定边界、对应激活/workspace 峰值、请求边际 KV/admission、不同分布下真实 forward 吞吐与通信竞争。有效带宽、逐层时间不是本阶段必需项。
本阶段未变更服务或模型代码，未开启运行期协调，未进行分布搜索。

<!-- dma-calibration:begin -->
## DMA 带宽实测（info_collect 必需输入）

本次为已执行的真实 DMA demo，不是标称 NVLink 带宽换算。8 张 GPU（NVIDIA H20）；不加载模型、不运行推理计算。完整拓扑和版本见 `bandwidth.json`。

- 驱动 `535.161.08`，PyTorch `2.11.0+cu130`，CUDA runtime `13.0`。
- 每层 payload：gate/up 566,231,040 bytes + down 283,115,520 bytes = **849,346,560 bytes（810 MiB）**；使用等字节数的合成数据，非模型权重内容。
- 每 GPU 一个进程；使用生产 `SidpCudaMemcpy` 的接收卡 context raw IPC 映射、两次 DMA/层、两个滚动接收 slots、原生 CUDA Graph。每个 owner 复用一份合成 FFN 源数据；不复现逐层 compute/event 等待时间线。
- 每场景预热 3 次，再计时 9 次。GPU Event 包围一次 Graph replay；排除 IPC 建连、Graph capture 和数据校验。
- 表中每接收端带宽和时间先取其重复测量的 p50，再显示接收端间的范围。整组带宽按同一主机计时窗口内的总 payload 计算，包含启动偏差与 CPU 开销；不是把各卡峰值相加。
- GB/s 为十进制，GiB 为二进制；每份源→目标 payload 只计一次，不把发送和接收重复相加。
- 多进程仅在计时区域外对齐实验启动；这不是 SIDP 运行时协调，不改变 `coord_none`。

| 场景 | 每接收端层数/replay | 每接收端 p50 时间 ms | 每接收端 p50 GB/s | 整组公共窗口 p50 GB/s |
|---|---:|---:|---:|---:|
| 56 个有向卡对分别单独测试 | 16 | 34.289–34.296 | 396.25–396.32 | —（非同时执行） |
| 单对卡，1 层 | 1 | 2.149 | 395.29 | 391.43 |
| 单对卡，8 层 | 8 | 17.150 | 396.20 | 395.68 |
| 一对卡双向同时拉取 | 16 | 36.284–36.291 | 374.46–374.53 | 748.10 |
| 四组互不重叠的单向卡对 | 16 | 34.292–34.293 | 396.27–396.29 | 1583.42 |
| 八卡环，每卡从下一卡拉取 | 16 | 36.272–36.284 | 374.53–374.66 | 2990.84 |
| 七卡同时从 owner 0 拉取 | 16 | 237.309–238.076 | 57.08–57.27 | 399.50 |
| 八卡，每接收方轮流拉取其余七卡 | 14 | 31.896–32.038 | 371.15–372.80 | 2966.08 |

### 怎样用于层数候补筛选

候补的 batch 上限使用后续容量实测的 `B(n)`，不再用显存线性换算值代替。Qwen 当前同尺寸 FFN、固定两个 slots 的容量摸底，可先采用一种固定规则的合法分布；分布优化随后进行。

通信量与显存净释放分开计算：记上述每层 payload 为 W，每卡 fetch `n` 个非 owner FFN 时，稳态每 forward 接收 `n × W`；当前两 slot 同尺寸 identity 路径下，非空 plan 的结构净释放为 `(n − 2) × W`。owner 层始终常驻。跨 forward 的尾部预取计入稳态通信量，不重复计费。

`bandwidth.json` 保存上述全部场景及其来源，候补阶段直接读取 `references` 中的单对卡与均衡互传参考，不重新标定。不能把单对卡带宽同时分配给同一源的所有接收者，也不能拿热点分布的低带宽排除该层数的所有分布。

表中是纯搬运时间，**不是实际 decode latency 或完整 forward 的已证明下界**。实际 forward 还受计算、Event 依赖、可重叠窗口和显存带宽竞争影响。

以上实测值不是经证明不可超过的物理带宽上限。使用 `max(latency_origin, comm_bytes / BW_ref)` 筛选时，应标为乐观经验估计；若要数学意义上的硬排除，须另外给出成立的带宽上界和计算时间下界。独立服务的各源出向速率由接收方 forward 速率共同决定，不能按源服务自己的步数统计。

层数筛选和停止条件的详细约定见 `sidp/SIDP_SOP/layer_count_candidate_screening.md`。本次未运行新的容量、布局或模型吞吐测试。

### 校验与可复现输入

- 63 个场景均完成；每个接收槽的最终内容进行逐字节检查且通过，原始每轮 GPU 时间和主机时间保留。
- 所有 IPC 接收映射先关闭，再退出源进程；测试结束后八卡均无计算进程。
- 原始观测的路径由任务配置 `bandwidth.observations` 或本次 probe 输出指定；归档完整 JSON，使用下列 SHA256 与 `bandwidth.json` 的 provenance 对照。
- 原始 JSON SHA256：`686bcfd54eb3450352c497f638aef8dcf71d20ac7b34b35b78d584b2d80e2f50`。
- 执行 demo：`info_collect/scripts/probe_dma_bandwidth.py`；从冻结 JSON 确定性生成本补充：`info_collect/scripts/render_dma_bandwidth_report.py`。命令见 testcase README。
- 带宽代码指纹单独保存在 `bandwidth.json`，不改写容量观测的 `provenance.json`。实测重新运行会波动，golden 重放读取冻结 JSON，不要求重新测速得到完全相同的时间。

  - `/data00/kousaka/dp_comm_weight/sidp/SIDP_SOP/sop_dev/info_collect/scripts/probe_dma_bandwidth.py`：`f1a547431976cb31a4fed7e20171635aa77fb93ff6f4639380e5e030358062f9`
  - `/data00/models/Qwen2.5-VL-32B-Instruct/config.json`：`6a6152f97a7c91db7574ba13a6586fd2846438088befcce811511ad430d82280`
  - `sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py`：`f0f85857f221ca76bb8f86b89d9d2c42af8013735c9193421779ec044cd84670`

<!-- dma-calibration:end -->
