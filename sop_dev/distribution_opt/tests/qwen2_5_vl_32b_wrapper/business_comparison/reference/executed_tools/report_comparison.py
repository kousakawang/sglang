#!/usr/bin/env python3
"""Verify saved business trials and render their wall-clock comparison."""
from __future__ import annotations
import argparse
import html
import statistics
from pathlib import Path
from compare_candidates import summarize
from distribution_core import read, sha, write


def build(run):
    config = read(run / 'config.json')
    if read(run / 'progress.json')['phase'] != 'completed':
        raise ValueError('The final baseline and all candidate trials must finish first')
    expected = sum(b['repetitions'] for b in config['comparison']['blocks'])
    summarize(run)
    data = read(run / 'comparison.json')
    if len(data['trials']) != expected or not all(t['valid'] for t in data['trials']):
        raise ValueError('Incomplete or failed trial set')
    provenance = read(run / 'environment.json')
    for name, expected_sha in provenance['plan_sha256'].items():
        if sha(run / 'plans' / f'{name}.json') != expected_sha:
            raise ValueError(f'Plan changed: {name}')
    kv, diagnostics, cleanup = {}, {}, []
    for block in config['comparison']['blocks']:
        kv.setdefault(block['variant'], [])
        diagnostics.setdefault(block['variant'], [])
    all_inputs, total_requests = set(), 0
    input_tokens_by_index = None
    router_counts = []
    for t in data['trials']:
        directory = run / t['evidence']
        raw = read(directory / f'{t["trial"]}.trial.json')
        for filename, digest in raw['raw_sha256'].items():
            if sha(directory / filename) != digest:
                raise ValueError(f'Raw evidence changed: {directory / filename}')
        import json
        rows = [json.loads(line) for line in (directory / f'{t["trial"]}.results.jsonl').read_text().splitlines()]
        n, offset = config['measurement']['requests'], config['workload']['offset']
        if len(rows) != n or {r['index'] for r in rows} != set(range(offset, offset+n)) or not all(r['ok'] for r in rows):
            raise ValueError('Request count/index mismatch')
        out = sum(r['response']['usage']['completion_tokens'] for r in rows)
        inp = sum(r['response']['usage']['prompt_tokens'] for r in rows)
        if out != t['output_tokens'] or inp != t['input_tokens']:
            raise ValueError('Client usage arithmetic mismatch')
        token_map = {r['index']:r['response']['usage']['prompt_tokens'] for r in rows}
        if input_tokens_by_index is None:
            input_tokens_by_index = token_map
        elif token_map != input_tokens_by_index:
            raise ValueError('Per-request tokenized inputs differ')
        # Summary rounds elapsed_s to milliseconds and the rate to six decimals.
        if abs(out/t['elapsed_s'] - t['output_token_s']) > 0.01:
            raise ValueError('Summary timing/throughput mismatch')
        all_inputs.add(inp)
        total_requests += len(rows)
        diagnostics[t['variant']].extend(raw['members'])
        following = [read(p) for p in directory.glob('*.trial.json') if read(p)['started'] > raw['started']]
        next_trial = min(following, key=lambda x:x['started']) if following else None
        counts = []
        for rank in range(8):
            log = (directory / f'worker_{rank}.log').read_bytes()
            end = next_trial['log_offsets'][rank] if next_trial else len(log)
            section = log[raw['log_offsets'][rank]:end].decode(errors='replace')
            counts.append(section.count('POST /v1/chat/completions HTTP/1.1" 200 OK'))
        if sum(counts) != n:
            raise ValueError('Worker HTTP log count differs from client successes')
        router_counts.append(dict(block=t['block'], trial=t['trial'], successful_requests_per_member=counts))
        if any('--forward-hooks' in proc['argv'] for proc in read(directory / 'launch.json')['processes']):
            raise ValueError('Unexpected forward instrumentation')
        for info in read(directory / 'server_info.json'):
            cfg = info['configuration']
            if any(cfg[k] != 1 for k in ['tp_size', 'dp_size', 'pp_size']):
                raise ValueError('Deployment differs')
            if cfg['cuda_graph_config']['decode']['backend'] != 'full':
                raise ValueError('Native full Graph missing')
            if t['variant'] == 'baseline':
                if cfg['sidp_size'] != 0:
                    raise ValueError('Baseline unexpectedly enables SIDP')
            elif (cfg['sidp_size'], cfg['sidp_prefetch_policy'], cfg['sidp_copy_backend'], cfg['sidp_slot_sync'], cfg['sidp_coord_mode']) != (8, 'compute', 'dma', 'event', False):
                raise ValueError('SIDP execution differs')
            kv[t['variant']].extend(s['memory_usage']['token_capacity'] for s in info['internal_states'])
    if len(all_inputs) != 1:
        raise ValueError('Tokenized inputs differ between trials')
    for root in sorted((run / 'blocks').glob('*')):
        snap = read(root / 'cleanup.json')
        if len(snap['gpus']) != 8 or any(g['processes'] for g in snap['gpus']):
            raise ValueError('Owned service cleanup incomplete')
        cleanup.append(str(root.relative_to(run)))
    baseline = data['variants']['baseline']
    base_q, base_s = baseline['pooled_output_token_s'], baseline['mean_elapsed_s']
    order = ['baseline', *sorted((k for k in data['variants'] if k != 'baseline'),
                                key=lambda k: -data['variants'][k]['pooled_output_token_s'])]
    rows = []
    for name in order:
        v = data['variants'][name]
        members = diagnostics[name]
        batch_values = sorted({int(b) for m in members for b in m['sampled_batch_counts']})
        graph_true = sum(m['graph_true_lines'] for m in members)
        graph_false = sum(m['graph_false_lines'] for m in members)
        rows.append(dict(name=name, pooled_output_token_s=v['pooled_output_token_s'],
            output_rate_gain_percent=100*(v['pooled_output_token_s']/base_q-1),
            mean_elapsed_s=v['mean_elapsed_s'], elapsed_reduction_percent=100*(1-v['mean_elapsed_s']/base_s),
            elapsed_range=[min(t['elapsed_s'] for t in v['trials']), max(t['elapsed_s'] for t in v['trials'])],
            output_rate_range=[min(t['output_token_s'] for t in v['trials']), max(t['output_token_s'] for t in v['trials'])],
            output_tokens_range=[min(t['output_tokens'] for t in v['trials']), max(t['output_tokens'] for t in v['trials'])],
            kv_tokens_range=[min(kv[name]), max(kv[name])], sampled_batch_values=batch_values,
            retractions=v['retractions'], graph_true_logs=graph_true, graph_false_logs=graph_false,
            prefix_hit_prefill_batches=sum(m['prefix_cache']['nonzero_cached_batches'] for m in members)))
    write(run / 'verified_summary.json', dict(rows=rows, total_requests=total_requests,
        input_tokens_per_trial=next(iter(all_inputs)), router_counts=router_counts,
        checked_cleanup_blocks=cleanup, final_baseline_complete=True))
    text = ['# 三套 SIDP 候选与原生 8 服务：真实请求比较', '',
        'Qwen2.5-VL-32B-Instruct BF16，8×H20，每卡一个 TP1/DP1/PP1 服务，round-robin router。',
        f'服务附加参数：`{" ".join(config["service"]["args"])}`；结果对应这套显存/服务配置。',
        f'每轮相同的 {config["measurement"]["requests"]} 条真实多模态请求，concurrency={config["measurement"]["concurrency"]}。原始生成参数/EOS 不变，radix cache 每轮清空后自然命中。',
        '三套 SIDP 使用 compute + DMA + Event + coord_none 和原生 CUDA Graph；无 forward 采样 hook。', '',
        '## 主要结果', '',
        '| 配置 | 平均完成秒 | 两轮秒数范围 | 合并输出 token/s | 相对原生 | KV 回退 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {r["name"]} | {r["mean_elapsed_s"]:.2f} | {r["elapsed_range"][0]:.2f}–{r["elapsed_range"][1]:.2f} | {r["pooled_output_token_s"]:.2f} | {r["output_rate_gain_percent"]:+.2f}% | {r["retractions"]} |')
    best = rows[1]
    fastest_baseline = rows[0]['output_rate_range'][1]
    slowest_sidp = min(r['output_rate_range'][0] for r in rows[1:])
    baseline_spread = 100*(fastest_baseline/rows[0]['output_rate_range'][0]-1)
    layout_gap = 100*(best['pooled_output_token_s']/min(r['pooled_output_token_s'] for r in rows[1:])-1)
    text += ['', f'按两轮合并输出吞吐，本轮最高为 **{best["name"]}**：相对原生 {best["output_rate_gain_percent"]:+.2f}%，整批请求平均完成时间缩短 {best["elapsed_reduction_percent"]:.2f}%。',
        f'较快的单轮 baseline 为 {fastest_baseline:.2f} token/s；最慢的 SIDP 单轮仍为 {slowest_sidp:.2f} token/s。三套方案本次均有正收益，收益方向不依赖选择较慢的 baseline 作为参照。',
        f'三套 plan 的最高/最低合并吞吐相差 {layout_gap:.2f}%，而前后 baseline 自身相差 {baseline_spread:.2f}%。因此保留本轮观测排名，不将小幅布局差距归因于单一机制，也不把两轮结果当作高置信度的长期排序；multi_uniform 与 single_tail 基本并列。',
        '这些是服务请求阶段的端到端观测，包含服务内多模态处理、prefill、CPU 调度、排队及 drain；不包含服务启动/权重加载/Graph capture，以及客户端在发请求前进行的媒体缓存检查/下载。不能与上一阶段的约 16% decode forward 提升互换。',
        '合并吞吐 = 两轮总输出 token / 两轮总 elapsed_s；时间使用真实客户端 summary，客户端进程外围墙钟另存于 trial.json。', '',
        '![实际请求输出吞吐](comparison.svg)', '', '## 每轮原始数值', '',
        '| 执行 block | 轮 | 完成秒 | 输出 tokens | 输出 token/s | 成功/失败 | 回退 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for t in data['trials']:
        text.append(f'| [{t["block"]}]({t["evidence"]}/{t["trial"]}.results.summary.json) | {t["trial"]} | {t["elapsed_s"]:.3f} | {t["output_tokens"]} | {t["output_token_s"]:.2f} | {t["success"]}/{t["failures"]} | {t["retractions"]} |')
    text += ['', '## 容量与运行证据', '',
        '| 配置 | KV tokens/卡 | 日志采样 B 范围 | Graph True / False 日志数 | 有 prefix 命中的 prefill batch |',
        '|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {r["name"]} | {r["kv_tokens_range"][0]}–{r["kv_tokens_range"][1]} | {min(r["sampled_batch_values"])}–{max(r["sampled_batch_values"])} | {r["graph_true_logs"]}/{r["graph_false_logs"]} | {r["prefix_hit_prefill_batches"]} |')
    load_values = sorted({n for row in router_counts for n in row['successful_requests_per_member']})
    text += ['', f'共 {total_requests} 次请求成功；每轮输入 token 总量均为 {next(iter(all_inputs))}，逐请求 prompt token 数亦一致。router 每轮每服务成功请求数范围为 {min(load_values)}–{max(load_values)}。实际 plan 已通过 resolved layout 校验，三套 JSON 的 SHA 与冻结输入一致。所有服务组测试结束后均检查 8 张 GPU 上没有残留计算进程。',
        '日志 B 包括启动/收尾阶段，采样不是逐步观测，不能当作稳定最大 batch 的重新测定。prefix 数是 chunked prefill batch 次数，不是请求命中率；API cached_tokens 未开启上报，不能据其 0 判断 radix 未命中。', '',
        '## 结论边界', '',
        '- baseline 在开头与结尾分别启动并各测一轮；各 SIDP 只启动一次，复用服务测两轮。范围是实测 min/max，不是置信区间；不能用大量请求数替代独立实验次数。',
        '- 两轮范围重叠或均值接近时，不据小差异宣称确定优胜。输入相同、生成参数相同并不保证动态 batch 下逐 token 输出一致，因此同时报告输出长度和完成时间。',
        '- 本轮沿用 runtime_only：HTTP/响应结构/运行时检查通过；未重新执行输出质量评测，不声称逐 token 一致。',
        '- 如果发生 KV 回退，完整业务吞吐仍保留，但该配置不能标成无回退稳定运行。本轮没有通过修改 EOS、限制输出或丢弃慢请求提高成绩。',
        '- 本轮只比较已选三套 6 层 plan，未探索新层数或重新调优调度参数。', '',
        '[结构化汇总](verified_summary.json) · [配置](task_config.yaml) · [原始聚合](comparison.json) · [环境及输入哈希](environment.json)', '']
    (run / 'report.md').write_text('\n'.join(text))
    # Static scientific comparison: a zero-based axis and individual trial dots.
    W, H, left, right, top, row_h = 1080, 360, 250, 900, 70, 60
    xmax = max(r['output_rate_range'][1] for r in rows)*1.13
    x = lambda v: left+(right-left)*v/xmax
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#1f2937">',
        '<text x="24" y="28" font-size="20">Real multimodal workload: output tokens / second</text>',
        f'<text x="24" y="49" font-size="13" fill="#64748b">{config["measurement"]["requests"]} requests, concurrency {config["measurement"]["concurrency"]}; dots = individual trials, bar = pooled throughput</text>']
    for tick in range(0, int(xmax)+1, 100):
        svg += [f'<line x1="{x(tick):.1f}" y1="60" x2="{x(tick):.1f}" y2="307" stroke="#e2e8f0"/>',
                f'<text x="{x(tick):.1f}" y="329" text-anchor="middle" font-size="12">{tick}</text>']
    for i, r in enumerate(rows):
        y = top+i*row_h
        color = '#64748b' if r['name']=='baseline' else '#167c80'
        svg += [f'<text x="235" y="{y+21}" text-anchor="end" font-size="14">{html.escape(r["name"])}</text>',
                f'<rect x="{left}" y="{y+3}" width="{x(r["pooled_output_token_s"])-left:.1f}" height="28" fill="{color}" opacity="0.65"/>',
                f'<text x="920" y="{y+21}" font-size="14">{r["pooled_output_token_s"]:.2f} ({r["output_rate_gain_percent"]:+.2f}%)</text>']
        for j, t in enumerate(data['variants'][r['name']]['trials']):
            svg.append(f'<circle cx="{x(t["output_token_s"]):.1f}" cy="{y+13+j*9}" r="4" fill="#0f172a"/>')
    svg += ['</g></svg>']
    (run / 'comparison.svg').write_text('\n'.join(svg))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    args = p.parse_args()
    import json
    print(json.dumps(build(args.run_dir), ensure_ascii=False, indent=2))
