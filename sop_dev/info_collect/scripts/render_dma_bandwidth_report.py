#!/usr/bin/env python3
"""Produce bandwidth.json and a DMA section from a completed Qwen probe.

Uses a frozen probe JSON, never reruns measurements or edits capacity products.
The recorded source hashes identify the code used for that probe, independently
of the historical info_collect provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


NOTICE = """<!-- dma-calibration-notice:begin -->
> 版本说明：下面的容量正文是 IPC 修复前的历史快照；末尾「DMA 带宽实测补充」使用修复后的 raw IPC 路径，于 2026-09-17 单独测量。旧正文中“尚未归因”“有效带宽不是必需项”等表述保留为历史记录。约 2.24 GiB/卡的容量差额已在独立修复实验中回收，详见 `info_collect/investigations/kv_gap/fix/report.md`；本次只追加带宽证据，没有重新采集容量或运行模型推理，不能将旧 KV 数值当作修复后的容量。
<!-- dma-calibration-notice:end -->

"""
BEGIN = "<!-- dma-calibration:begin -->"
END = "<!-- dma-calibration:end -->"


def validate(data):
    if not data.get('completed') or not data.get('no_model_compute'):
        raise ValueError('Need a completed isolated DMA measurement')
    if len(data['cases']) != 63 or len({c['name'] for c in data['cases']}) != 63:
        raise ValueError('Expected the complete 63-case Qwen calibration')
    if data['layer_bytes'] != sum(data['payload_component_bytes']):
        raise ValueError('Inconsistent FFN payload size')
    expected_names = {f'isolated_{s}_to_{r}' for s in range(8) for r in range(8) if s != r}
    expected_names.update({'pair_0_to_1_one_layer', 'pair_0_to_1_eight_layers',
                          'pair_bidirectional', 'four_disjoint_pairs', 'ring8',
                          'fanout7_from_0', 'balanced_all_peers'})
    if {c['name'] for c in data['cases']} != expected_names:
        raise ValueError('Missing required traffic scenario')
    for case in data['cases']:
        if not case['correct'] or not all(r['correct'] for r in case['raw']):
            raise ValueError(f'Incorrect DMA result: {case["name"]}')
        by_rank = {r['rank']: r for r in case['raw']}
        if set(by_rank) != set(range(8)):
            raise ValueError('Missing worker result')
        owners = case['owners_per_replay']
        if len(owners) != 8 or any(o not in range(8) or o == r for r, seq in enumerate(owners) for o in seq):
            raise ValueError('Invalid owner mapping')
        active = {r for r, seq in enumerate(owners) if seq}
        if (len(case['members']) != len(active)
                or {m['rank'] for m in case['members']} != active
                or {r for r, row in by_rank.items() if row['timings']} != active):
            raise ValueError('Missing or duplicated active receiver')
        total = 0
        for member in case['members']:
            raw = by_rank[member['rank']]['timings']
            size = len(case['owners_per_replay'][member['rank']]) * data['layer_bytes']
            times = [r['cuda_ms'] for r in raw]
            if len(times) != data['repeats'] or any(not math.isfinite(t) or t <= 0 for t in times):
                raise ValueError('Missing or invalid GPU timing')
            if size != member['bytes_per_replay']:
                raise ValueError('Incorrect payload accounting')
            expected = size / (statistics.median(times) * 1e6)
            if not math.isclose(expected, member['payload_GBps_p50'], rel_tol=1e-12):
                raise ValueError('GPU bandwidth does not match raw timings')
            for key, actual in [('cuda_ms_min', min(times)), ('cuda_ms_p50', statistics.median(times)),
                                ('cuda_ms_max', max(times)), ('payload_GBps_best', size / (min(times) * 1e6))]:
                if not math.isclose(member[key], actual, rel_tol=1e-12):
                    raise ValueError('Timing summary does not match raw timings')
            total += size
        aggregate = []
        for i in range(data['repeats']):
            trial = [by_rank[m['rank']]['timings'][i] for m in case['members']]
            ns = max(r['host_finish_ns'] for r in trial) - min(r['host_launch_ns'] for r in trial)
            aggregate.append(total / ns)
        if not math.isclose(statistics.median(aggregate), case['aggregate_payload_GBps_host_window_p50'], rel_tol=1e-12):
            raise ValueError('Group bandwidth does not match common host windows')
    for phase in ('before', 'after'):
        if len(data[phase]['devices']) != 8 or any(d['processes'] for d in data[phase]['devices']):
            raise ValueError(f'Expected eight idle GPUs {phase} the probe')


def span(values, digits=2):
    a, b = min(values), max(values)
    return f'{a:.{digits}f}' if len(values) == 1 else f'{a:.{digits}f}–{b:.{digits}f}'


def summarize(data, raw_hash):
    """Machine-readable input for candidate screening, not a throughput bound."""
    validate(data)
    cases = {c['name']: c for c in data['cases']}
    groups = {
        'isolated_directed_pairs': [c for c in data['cases'] if c['name'].startswith('isolated_')],
        'bidirectional_pair': [cases['pair_bidirectional']],
        'balanced_ring': [cases['ring8']],
        'balanced_all_peers': [cases['balanced_all_peers']],
        'single_source_fanout': [cases['fanout7_from_0']],
    }
    references = {}
    for name, selected in groups.items():
        rates = [m['payload_GBps_p50'] * 1e9 for c in selected for m in c['members']]
        references[name] = dict(
            receiver_bytes_per_second=dict(min=min(rates), median=statistics.median(rates), max=max(rates)),
            statistic='distribution of receiver p50 payload rates, not a physical bandwidth bound',
            scenarios=[c['name'] for c in selected])
    return dict(schema_version=1, stage='info_collect', status='measured_reference',
        adapter='qwen2_5_vl_bf16_tp1_pp1_8g',
        scope=dict(member_count=8, copy_backend='dma', ipc='requester_context_raw_cuda_ipc',
            graph=True, receiving_slots=2, model_compute_included=False,
            runtime_coordination='none; host alignment is probe orchestration only',
            compatibility_with_current_task='must_be_checked_by_agent; frozen data alone is not a live environment check'),
        units=dict(payload='bytes', bandwidth='bytes_per_second', latency='milliseconds'),
        payload=dict(layer_bytes=data['layer_bytes'], component_bytes=data['payload_component_bytes']),
        sampling=dict(warmup=data['warmup'], repeats=data['repeats'], default_layer_copies=data['layer_copies']),
        environment=dict(driver=data['before']['driver'], topology=data['topology'],
            devices=[dict(gpu=g['gpu'], name=g['name'], total_bytes=g['total_bytes'],
                          **data['workers'][g['gpu']]) for g in data['before']['devices']]),
        references=references,
        scenarios=[dict(name=c['name'], owners_per_replay=c['owners_per_replay'],
            receivers=[dict(rank=m['rank'], payload_bytes=m['bytes_per_replay'],
                cuda_ms=dict(min=m['cuda_ms_min'], p50=m['cuda_ms_p50'], max=m['cuda_ms_max']),
                payload_bytes_per_second_p50=m['payload_GBps_p50'] * 1e9,
                payload_bytes_per_second_best=m['payload_GBps_best'] * 1e9) for m in c['members']],
            group_payload_bytes_per_second_host_window_p50=c['aggregate_payload_GBps_host_window_p50'] * 1e9,
            host_launch_skew_ms_max=c['host_launch_skew_ms_max'], final_payload_correct=c['correct'])
            for c in data['cases']],
        limitations=['empirical DMA reference, not certified bandwidth upper bound',
            'no model compute, Event dependency timeline, or layout throughput measured',
            'source fanout and compute contention cannot be ignored in subsequent measurements',
            'aggregate payload counted once using a common host window'],
        provenance=dict(raw_probe_sha256=raw_hash, measured_source_sha256=data['source_sha256'],
            summarizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def render(data, raw_hash):
    validate(data)
    cases = {c['name']: c for c in data['cases']}
    isolated = [c for c in data['cases'] if c['name'].startswith('isolated_')]
    if len(isolated) != 56:
        raise ValueError('Missing directed-pair measurements')
    labels = [
        ('单对卡，1 层', 'pair_0_to_1_one_layer'),
        ('单对卡，8 层', 'pair_0_to_1_eight_layers'),
        ('一对卡双向同时拉取', 'pair_bidirectional'),
        ('四组互不重叠的单向卡对', 'four_disjoint_pairs'),
        ('八卡环，每卡从下一卡拉取', 'ring8'),
        ('七卡同时从 owner 0 拉取', 'fanout7_from_0'),
        ('八卡，每接收方轮流拉取其余七卡', 'balanced_all_peers'),
    ]
    gpu_names = ', '.join(sorted({g['name'] for g in data['before']['devices']}))
    lines = [BEGIN, '## DMA 带宽实测（info_collect 必需输入）', '',
        f'本次为已执行的真实 DMA demo，不是标称 NVLink 带宽换算。8 张 GPU（{gpu_names}）；不加载模型、不运行推理计算。完整拓扑和版本见 `bandwidth.json`。', '',
        f'- 驱动 `{data["before"]["driver"]}`，PyTorch `{data["workers"][0]["torch_version"]}`，CUDA runtime `{data["workers"][0]["cuda_runtime"]}`。',
        f'- 每层 payload：gate/up {data["payload_component_bytes"][0]:,} bytes + down {data["payload_component_bytes"][1]:,} bytes = **{data["layer_bytes"]:,} bytes（{data["layer_bytes"] / 2**20:.0f} MiB）**；使用等字节数的合成数据，非模型权重内容。',
        '- 每 GPU 一个进程；使用生产 `SidpCudaMemcpy` 的接收卡 context raw IPC 映射、两次 DMA/层、两个滚动接收 slots、原生 CUDA Graph。每个 owner 复用一份合成 FFN 源数据；不复现逐层 compute/event 等待时间线。',
        f'- 每场景预热 {data["warmup"]} 次，再计时 {data["repeats"]} 次。GPU Event 包围一次 Graph replay；排除 IPC 建连、Graph capture 和数据校验。',
        '- 表中每接收端带宽和时间先取其重复测量的 p50，再显示接收端间的范围。整组带宽按同一主机计时窗口内的总 payload 计算，包含启动偏差与 CPU 开销；不是把各卡峰值相加。',
        '- GB/s 为十进制，GiB 为二进制；每份源→目标 payload 只计一次，不把发送和接收重复相加。',
        '- 多进程仅在计时区域外对齐实验启动；这不是 SIDP 运行时协调，不改变 `coord_none`。', '',
        '| 场景 | 每接收端层数/replay | 每接收端 p50 时间 ms | 每接收端 p50 GB/s | 整组公共窗口 p50 GB/s |',
        '|---|---:|---:|---:|---:|',
        f'| 56 个有向卡对分别单独测试 | {data["layer_copies"]} | {span([c["members"][0]["cuda_ms_p50"] for c in isolated], 3)} | {span([c["members"][0]["payload_GBps_p50"] for c in isolated])} | —（非同时执行） |']
    for label, name in labels:
        case = cases[name]
        members = case['members']
        counts = {m['bytes_per_replay'] // data['layer_bytes'] for m in members}
        if len(counts) != 1:
            raise ValueError('Unexpected nonuniform replay payload')
        lines.append(f'| {label} | {counts.pop()} | {span([m["cuda_ms_p50"] for m in members], 3)} | {span([m["payload_GBps_p50"] for m in members])} | {case["aggregate_payload_GBps_host_window_p50"]:.2f} |')
    lines += ['', '### 怎样用于层数候补筛选', '',
        '候补的 batch 上限使用后续容量实测的 `B(n)`，不再用显存线性换算值代替。Qwen 当前同尺寸 FFN、固定两个 slots 的容量摸底，可先采用一种固定规则的合法分布；分布优化随后进行。', '',
        '通信量与显存净释放分开计算：记上述每层 payload 为 W，每卡 fetch `n` 个非 owner FFN 时，稳态每 forward 接收 `n × W`；当前两 slot 同尺寸 identity 路径下，非空 plan 的结构净释放为 `(n − 2) × W`。owner 层始终常驻。跨 forward 的尾部预取计入稳态通信量，不重复计费。', '',
        '`bandwidth.json` 保存上述全部场景及其来源，候补阶段直接读取 `references` 中的单对卡与均衡互传参考，不重新标定。不能把单对卡带宽同时分配给同一源的所有接收者，也不能拿热点分布的低带宽排除该层数的所有分布。', '',
        '表中是纯搬运时间，**不是实际 decode latency 或完整 forward 的已证明下界**。实际 forward 还受计算、Event 依赖、可重叠窗口和显存带宽竞争影响。', '',
        '以上实测值不是经证明不可超过的物理带宽上限。使用 `max(latency_origin, comm_bytes / BW_ref)` 筛选时，应标为乐观经验估计；若要数学意义上的硬排除，须另外给出成立的带宽上界和计算时间下界。独立服务的各源出向速率由接收方 forward 速率共同决定，不能按源服务自己的步数统计。', '',
        '层数筛选和停止条件的详细约定见 `sidp/SIDP_SOP/layer_count_candidate_screening.md`。本次未运行新的容量、布局或模型吞吐测试。', '',
        '### 校验与可复现输入', '',
        f'- {len(data["cases"])} 个场景均完成；每个接收槽的最终内容进行逐字节检查且通过，原始每轮 GPU 时间和主机时间保留。',
        '- 所有 IPC 接收映射先关闭，再退出源进程；测试结束后八卡均无计算进程。',
        '- 原始观测的路径由任务配置 `bandwidth.observations` 或本次 probe 输出指定；归档完整 JSON，使用下列 SHA256 与 `bandwidth.json` 的 provenance 对照。',
        f'- 原始 JSON SHA256：`{raw_hash}`。',
        '- 执行 demo：`info_collect/scripts/probe_dma_bandwidth.py`；从冻结 JSON 确定性生成本补充：`info_collect/scripts/render_dma_bandwidth_report.py`。命令见 testcase README。',
        '- 带宽代码指纹单独保存在 `bandwidth.json`，不改写容量观测的 `provenance.json`。实测重新运行会波动，golden 重放读取冻结 JSON，不要求重新测速得到完全相同的时间。', '']
    for name, sha in sorted(data['source_sha256'].items()):
        lines.append(f'  - `{name}`：`{sha}`')
    lines += ['', END]
    return '\n'.join(lines)


def update(report, addition, historical_capacity=False):
    text = report.read_text(encoding='utf-8')
    if text.startswith(NOTICE):
        text = text[len(NOTICE):]
        historical_capacity = True
    if BEGIN in text:
        body, old = text.split(BEGIN, 1)
        if old.count(END) != 1 or old.split(END, 1)[1].strip():
            raise ValueError('Unexpected content after DMA section; refusing to discard it')
        text = body
    report.write_text((NOTICE if historical_capacity else '') + text.rstrip() + '\n\n' + addition + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Existing info report to update')
    parser.add_argument('--summary', type=Path, help='Write the required products/bandwidth.json')
    parser.add_argument('--historical-capacity', action='store_true', help='Mark the Qwen testcase pre-fix capacity snapshot')
    args = parser.parse_args()
    if not args.report and not args.summary:
        parser.error('At least --summary or --report is required')
    raw = args.probe.read_bytes()
    data, raw_hash = json.loads(raw), hashlib.sha256(raw).hexdigest()
    summary = summarize(data, raw_hash)
    if args.report:
        update(args.report, render(data, raw_hash), args.historical_capacity)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(report=str(args.report) if args.report else None,
                         summary=str(args.summary) if args.summary else None,
                         probe_sha256=raw_hash, cases=63)))


if __name__ == '__main__':
    main()
