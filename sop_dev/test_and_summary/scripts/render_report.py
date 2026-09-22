"""Deterministic Markdown and standalone SVG products; no plotting dependency."""
import html
import copy
import json
import shlex
from pathlib import Path

RED, BLUE, GRAY = '#c62828', '#1565c0', '#64748b'


def svg_start(width, height, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<title>' + html.escape(title) + '</title>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">']


def text(x, y, value, size=14, color='#172033', extra=''):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" {extra}>{html.escape(str(value))}</text>'


def layout_svg(name, plan, baseline=False):
    layers, world = plan['num_layers'], plan['world_size']
    cell, left, block_gap = 16, 118, 9
    width = left + layers*cell + ((layers-1)//8)*block_gap + 24
    height = 178 + world*32
    x = lambda layer: left + layer*cell + (layer//8)*block_gap
    svg = svg_start(width, height, name + ': per-rank FFN weight sources and receive buffers')
    svg += [text(20, 28, name, 21),
        text(20, 51, 'C = resident FFN; digit = source rank. Every layer still computes. Layer IDs are zero-based.', 13),
        text(20, 73, 'Red = recv_buffer_1 (slot0)', 13, RED),
        text(295, 73, 'Blue = recv_buffer_2 (slot1)', 13, BLUE),
        text(586, 73, 'Static layer positions, not DMA timestamps or aligned rank progress.', 12, GRAY)]
    for layer in range(layers):
        svg.append(text(x(layer)+cell/2, 103, layer, 9, GRAY, 'text-anchor="middle"'))
    for rank in range(world):
        y = 115 + rank*32
        svg.append(text(20, y+18, f'rank {rank}', 14))
        svg.append(f'<rect x="{left-5}" y="{y-2}" width="{width-left-9}" height="27" rx="4" fill="{("#f8fafc" if rank%2==0 else "#ffffff")}"/>')
        for layer in range(layers):
            c = plan['ranks'][rank]['cells'][layer]
            symbol = 'C' if baseline else c['symbol']
            buffer = None if baseline else c['recv_buffer']
            color = GRAY if buffer is None else RED if buffer == 1 else BLUE
            if buffer:
                fill = '#ffebee' if buffer == 1 else '#e3f2fd'
                svg.append(f'<rect x="{x(layer)}" y="{y}" width="{cell}" height="24" rx="3" fill="{fill}"/>')
            title = f'rank={rank}, layer={layer}, source={c["source_rank"] if buffer else "local"}, recv_buffer={buffer}'
            svg.append(f'<g data-rank="{rank}" data-layer="{layer}" data-buffer="{buffer or 0}"><title>{html.escape(title)}</title>')
            svg.append(text(x(layer)+cell/2, y+17, symbol, 13, color,
                'text-anchor="middle" font-family="monospace" font-weight="600"'))
            svg.append('</g>')
    svg += [text(20, height-17, 'Buffer assignment follows fetch order j % 2; owner layers remain resident. All C for the native baseline.', 12, GRAY), '</g></svg>']
    return '\n'.join(svg) + '\n'


def combined_layout_svg(report):
    """Align all strategies for each physical rank on one shared layer axis."""
    names = report['business_ranking']
    example = report['layouts'][names[0]]
    layers, world = example['num_layers'], example['world_size']
    cell, left, block_gap, row_h = 16, 280, 9, 25
    width = left + layers*cell + ((layers-1)//8)*block_gap + 24
    group_h = len(names)*row_h + 17
    height = 176 + world*group_h + 42
    x = lambda layer: left + layer*cell + (layer//8)*block_gap
    svg = svg_start(width, height, 'Compare FFN weight placement by rank and layer')
    svg += [text(20, 29, 'FFN placement comparison - same rank, adjacent strategies', 21),
        text(20, 52, 'C = resident FFN; digit = source rank. Every layer still computes. Layer IDs are zero-based.', 13),
        text(20, 75, 'Red = recv_buffer_1 (slot0)', 13, RED),
        text(310, 75, 'Blue = recv_buffer_2 (slot1)', 13, BLUE),
        text(630, 75, 'Layer positions, not a synchronized DMA timeline.', 13, GRAY)]
    for layer in range(layers):
        svg.append(text(x(layer)+cell/2, 104, layer, 9, GRAY, 'text-anchor="middle"'))
    svg.append(text(20, 135, 'baseline (all ranks)', 14))
    for layer in range(layers):
        svg.append(text(x(layer)+cell/2, 135, 'C', 13, GRAY, 'text-anchor="middle" font-family="monospace"'))
    for rank in range(world):
        top = 164 + rank*group_h
        svg.append(f'<rect x="12" y="{top-7}" width="{width-24}" height="{group_h-7}" rx="5" fill="{("#f5f7fa" if rank%2==0 else "#ffffff")}"/>')
        svg.append(text(24, top+row_h*(len(names)-1)/2+17, f'rank {rank}', 14, extra='font-weight="600"'))
        for index, name in enumerate(names):
            y = top+index*row_h
            svg.append(text(left-15, y+17, name, 12, extra='text-anchor="end"'))
            for layer, c in enumerate(report['layouts'][name]['ranks'][rank]['cells']):
                buffer = c['recv_buffer']
                color = GRAY if buffer is None else RED if buffer == 1 else BLUE
                if buffer:
                    svg.append(f'<rect x="{x(layer)}" y="{y}" width="{cell}" height="22" rx="3" fill="{("#ffebee" if buffer==1 else "#e3f2fd")}"/>')
                title = f'{name}: rank={rank}, layer={layer}, source={c["source_rank"] if buffer else "local"}, buffer={buffer}'
                svg.append(f'<g data-variant="{html.escape(name)}" data-rank="{rank}" data-layer="{layer}" data-buffer="{buffer or 0}"><title>{html.escape(title)}</title>')
                svg.append(text(x(layer)+cell/2, y+16, c['symbol'], 13, color,
                    'text-anchor="middle" font-family="monospace" font-weight="600"'))
                svg.append('</g>')
    svg += [text(20, height-22, 'Buffers alternate by fetch ordinal j % 2. Owner layers remain resident. Baseline is identical on all eight ranks.', 12, GRAY), '</g></svg>']
    return '\n'.join(svg)+'\n'


def retest_section(report, out, python_command=None):
    """Write inert configs and copyable commands; never execute a benchmark."""
    out = Path(out)
    try:
        artifact_path = out.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        artifact_path = out.resolve()
    prefix = Path('sidp/SIDP_SOP/sop_dev')
    runner = prefix/'test_and_summary/scripts/run_business.py'
    adapter = prefix/'sidp_adaptation/scripts/run_case.py'
    core = prefix/'test_and_summary/scripts/business_core.py'
    c = report['config']; names = ['baseline',*report['business_ranking'],'all']
    executable = python_command or c.get('execution',{}).get('python_command',['python3'])
    folder = out/'retest'; folder.mkdir(exist_ok=True)
    lines = ['## 6. 各方案的复测命令', '',
        '以下是待执行命令；生成本报告时没有执行。每次启动完整的 8 服务组和 router，完成请求后自动清理本次服务。', '',
        f'保持本轮参数：{c["measurement"]["requests"]} 请求、concurrency={c["measurement"]["concurrency"]}、offset={c["workload"]["offset"]}，原始 EOS、每轮清空 radix cache 后自然命中、原生 CUDA Graph、无 forward 采样 hook。模型、服务参数和数据路径均保存在各 JSON 配置中。', '',
        '从工作区根目录执行。先设置一次执行入口与新的运行 ID；本机 wrapper 和 GPU 容器直接执行二选一。下列命令逐条串行执行，共用 GPU/端口，不要并行启动。', '', '```bash',
        'SIDP_RETEST_PYTHON=('+' '.join(shlex.quote(x) for x in executable)+')',
        '# GPU 容器/远端本地 agent 直接执行时，改为：', '# SIDP_RETEST_PYTHON=(python3)',
        'SIDP_RETEST_ID="$(date +%Y%m%d_%H%M%S)"', '```', '',
        'custom transport 使用配置记录的 wrapper/SSH/容器规则；若上方默认入口是 python3，而当前没有本地 GPU，需先换成实际 wrapper。原始 JSONL、模型和 /mnt/tt_data 等媒体缓存需在执行环境存在。', '',
        '各配置直接引用本报告的 frozen plan，不重新运行分布生成器；命令将 plan、配置、客户端入口和被 import 的辅助模块显式作为参数传入，适配本次 wrapper 的文件同步规则。', '']
    for name in names:
        config = copy.deepcopy(c)
        config['task'] = dict(name=c['task']['name']+'_retest_'+name, mode='measure')
        config['inputs'] = dict(note='Replay fixed report plans. Per-variant runs are diagnostics; use all for baseline + all best3 comparison.')
        selected = report['business_ranking'] if name == 'all' else [] if name == 'baseline' else [name]
        plans = {n:str(artifact_path/'plans'/f'{n}.json') for n in selected}
        # Preserve the recorded block order/repeats for the complete replay;
        # individual runs keep only their original blocks (two fresh baseline launches).
        blocks = copy.deepcopy([b for b in c['comparison']['blocks'] if name == 'all' or b['variant'] == name])
        config['comparison'] = dict(plans=plans, blocks=blocks)
        config['execution']['extra_instructions'] = 'Follow the report execution entry. Synchronize run_business.py, business_core.py, adaptation run_case.py, this config, run_test.py and selected frozen plan files. No forward probe.'
        (folder/f'{name}.json').write_text(json.dumps(config,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
        title = '完整复测：baseline → 三种分布 → baseline' if name == 'all' else name
        lines += [f'### {title}', '', f'[复测配置](retest/{name}.json)' + (f' · [对应 plan](plans/{name}.json)' if name not in ('baseline','all') else ''), '',
            ('完整复测保留原始 block 顺序和轮数，适合重新比较相对 baseline 的收益。' if name == 'all' else
             '单独复测该方案，保留其原始轮数；单方案结果不用于跨运行重排本报告。'), '', '```bash',
            '"${SIDP_RETEST_PYTHON[@]}" '+shlex.quote(str(runner))+' run \\',
            '  --config '+shlex.quote(str(artifact_path/'retest'/f'{name}.json'))+' \\',
            f'  --run-dir "check_logs/qwen_business_retest_${{SIDP_RETEST_ID}}/{name}" \\',
            '  --runner '+shlex.quote(str(adapter))+' \\',
            '  --sync-files '+shlex.quote(str(core))+' '+shlex.quote(c['workload']['test_script']) +
                (''.join(' \\\n    '+shlex.quote(p) for p in plans.values()) if plans else ''), '```', '']
    lines += ['复测产物位于各命令的 `--run-dir`：`comparison.json` 汇总吞吐和耗时；`blocks/*/<variant>/*.results.summary.json` 是每轮请求指标；同目录保留 worker 日志和实际 resolved layout。运行目录必须是新的，不覆盖本报告。', '',
        '连接中断时先查状态，不能重复提交同一 run。下面以 single_uniform 为例，其他方案替换末尾目录名：', '', '```bash',
        '"${SIDP_RETEST_PYTHON[@]}" '+shlex.quote(str(runner))+' status \\',
        '  --run-dir "check_logs/qwen_business_retest_${SIDP_RETEST_ID}/n06_single_uniform"', '```', '']
    return lines


def throughput_svg(report):
    rows = report['variants']
    width, height, left, right = 1080, 110+len(rows)*62, 260, 850
    xmax = max(r['output_rate_range'][1] for r in rows)*1.12
    x = lambda value: left+(right-left)*value/xmax
    svg = svg_start(width, height, 'End-to-end business output throughput')
    svg += [text(20, 29, 'Business output throughput (token/s)', 22),
            text(20, 53, 'Bars = pooled throughput; dots = individual trials. Includes prefill, scheduling, queueing and drain.', 13, GRAY)]
    for tick in range(0, int(xmax)+1, 100):
        svg += [f'<line x1="{x(tick):.2f}" y1="68" x2="{x(tick):.2f}" y2="{height-39}" stroke="#e2e8f0"/>',
                text(x(tick), height-17, tick, 12, GRAY, 'text-anchor="middle"')]
    for i, row in enumerate(rows):
        y = 80+i*62
        color = GRAY if row['name'] == 'baseline' else '#087f8c'
        svg += [text(left-16, y+20, row['name'], 14, extra='text-anchor="end"'),
            f'<rect x="{left}" y="{y}" width="{x(row["pooled_output_token_s"])-left:.2f}" height="30" rx="3" fill="{color}" opacity="0.7"/>',
            text(right+12, y+20, f'{row["pooled_output_token_s"]:.2f} ({row["gain_percent"]:+.2f}%)', 15)]
        for j, trial in enumerate(t for t in report['trials'] if t['variant'] == row['name']):
            svg.append(f'<circle cx="{x(trial["output_token_s"]):.2f}" cy="{y+10+(j%3)*7}" r="4" fill="#111827"/>')
    return '\n'.join(svg + ['</g></svg>']) + '\n'


def hist_string(hist):
    return ', '.join(f'{b}:{n}' for b, n in hist['counts'].items())


def render(report, out, retest_python=None):
    out = Path(out)
    pictures = out / 'figures'
    pictures.mkdir(parents=True, exist_ok=True)
    (pictures / 'throughput.svg').write_text(throughput_svg(report))
    example = next(iter(report['layouts'].values()))
    (pictures / 'layout_baseline.svg').write_text(layout_svg('baseline', example, True))
    for name, plan in report['layouts'].items():
        (pictures / f'layout_{name}.svg').write_text(layout_svg(name, plan))
    (pictures / 'layout_comparison.svg').write_text(combined_layout_svg(report))
    c, rows, trials = report['config'], report['variants'], report['trials']
    gpu_names = ', '.join(sorted({g['name'] for g in report['environment']['gpus']}))
    best, baseline = rows[1], rows[0]
    gap = 100*(max(v['pooled_output_token_s'] for v in rows[1:])/min(v['pooled_output_token_s'] for v in rows[1:])-1)
    drift = 100*(baseline['output_rate_range'][1]/baseline['output_rate_range'][0]-1)
    lines = ['# SIDP 真实业务复核与总结', '',
        '**本报告仅重算已有实验数据，没有启动服务或重新发送请求。**', '',
        f'本轮最高已测 SIDP 配置：**{best["name"]}**，输出吞吐 **{best["pooled_output_token_s"]:.2f} token/s**，较原生 **{best["gain_percent"]:+.2f}%**；整批平均耗时缩短 **{best["elapsed_reduction_percent"]:.2f}%**。', '',
        f'按当前观测吞吐保留的配置：`{report["recommended_variant"]}`。这是已测工作负载下的结果，不是全局最优或长期排名保证。', '',
        '## 1. 实验规格与证据范围', '',
        f'- 模型：`{c["model"]["path"]}`，dtype=`{report["environment"]["model"]["torch_dtype"]}`。',
        f'- 部署：{len(report["environment"]["gpus"])} 张 {gpu_names}，8 个独立 TP1/DP1/PP1 服务，round-robin router。',
        f'- 服务参数：`{" ".join(c["service"]["args"])}`。',
        f'- 每轮：{c["measurement"]["requests"]} 条相同真实多模态请求，客户端 concurrency={c["measurement"]["concurrency"]}；原始输入、生成参数和 EOS 不变。',
        '- 缓存：每轮清空 radix cache 后自然命中共享 prefix；不是完全预热，也不是关闭缓存。',
        '- SIDP：FFN，compute + DMA + Event + coord_none，原生 CUDA Graph；没有 forward 采样 hook。',
        '- 计时：客户端请求阶段的 elapsed_s；包含服务内图像处理/prefill/decode/排队/调度/drain，排除服务启动、权重加载、capture 和客户端请求前的媒体缓存准备。',
        '- 输出验收：runtime_only；记录 HTTP/响应与运行错误，不声称本轮逐 token 一致或完成模型质量评测。',
        f'- 本次报告证据级别：`{report["verification"]["level"]}`；raw JSONL 检查={report["verification"]["raw_requests_checked"]}，完整 worker 日志检查={report["verification"]["raw_worker_logs_checked"]}。',
        '- compact 重放校验冻结 manifest、summary/trial 一致性、计划哈希及实际布局；无法重新检查未附带的原始响应和完整日志。', '',
        '## 2. 吞吐与 baseline 比较', '',
        '合并输出吞吐 = Σ输出 token / Σelapsed_s；不使用各轮吞吐的简单平均。客户端 concurrency 不是实际 decode batch。', '',
        '| 配置 | 轮数 | 平均完成秒 | 实测秒数范围 | 合并输出 token/s | 相对原生 | 成功/失败 | KV 回退 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v in rows:
        lines.append(f'| {v["name"]} | {v["trials"]} | {v["mean_elapsed_s"]:.2f} | {v["elapsed_range_s"][0]:.2f}–{v["elapsed_range_s"][1]:.2f} | {v["pooled_output_token_s"]:.2f} | {v["gain_percent"]:+.2f}% | {v["success"]}/{v["failures"]} | {v["retractions"]} |')
    lines += ['', '![业务吞吐](figures/throughput.svg)', '',
        f'三套 SIDP 最高/最低吞吐相差 {gap:.2f}%；baseline 前后轮吞吐相差 {drift:.2f}%。保留实测排名，微小差距不作机制归因或确定优胜。',
        'baseline 在开头、结尾各一次独立启动；各 SIDP 复用同次服务启动测两轮。范围是观测 min/max，不是置信区间。', '',
        '## 3. 每轮结果', '',
        '| block / trial | 完成秒 | 输出 tokens | 输出 token/s | 成功/失败 | KV 回退 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for t in trials:
        lines.append(f'| [{t["block"]}/{t["trial"]}](evidence/{t["evidence"]}) | {t["elapsed_s"]:.3f} | {t["output_tokens"]} | {t["output_token_s"]:.2f} | {t["success"]}/{t["failures"]} | {t["retractions"]} |')
    lines += ['', f'共 {report["total_requests"]} 次请求成功，每轮输入 token 总量 {trials[0]["input_tokens"]}。逐轮输出 token 数有变化，已列出；没有把输入相同等同于生成结果逐 token 相同。', '',
        '## 4. KV 容量与实际 decode 并发', '',
        '数据来自服务日志中 Decode batch 的 #running-req。覆盖启动与收尾，是日志采样计数，不是逐 step 记录、时间占比或稳定最大 batch 的重新测定。模式值是最常见的采样 B；不能把各卡 B 最大值相加称为同一时刻的整组并发。', '',
        '| 配置 | KV tokens/卡 | 采样 B 范围 | 最常见 B | Decode 日志数 | Graph True/False | prefix 命中 prefill batch 数 |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: |']
    for v in rows:
        ks = [n for p in v['per_rank'] for n in p['kv_token_capacity_range']]
        b = v['decode_batch']
        lines.append(f'| {v["name"]} | {min(ks)}–{max(ks)} | {b["min"]}–{b["max"]} | {b["modes"]} | {b["samples"]} | {sum(p["graph_true_logs"] for p in v["per_rank"])}/{sum(p["graph_false_logs"] for p in v["per_rank"])} | {sum(p["prefix_hit_prefill_batches"] for p in v["per_rank"])} |')
    lines += ['', 'prefix 列统计 chunked prefill batch，不是请求命中率；API cached_tokens 未开启上报时，0 不能作为未命中的证据。']
    for v in rows:
        lines += ['', f'### {v["name"]}：逐 rank decode 观测', '',
            '| rank | KV tokens | B 范围 | 最常见 B | B:日志次数 | KV 回退 |',
            '| ---: | ---: | ---: | --- | --- | ---: |']
        for r in v['per_rank']:
            b = r['decode_batch']
            lines.append(f'| {r["rank"]} | {r["kv_token_capacity_range"]} | {b["min"]}–{b["max"]} | {b["modes"]} | {hist_string(b)} | {r["retractions"]} |')
    lines += ['', '## 5. 各方案的通信层、源 rank 与接收 buffer', '',
        '**图例：C = 本地常驻 FFN；数字 = 该层 FFN 从哪个 SIDP rank 拉取。所有位置均执行模型计算，数字不是跳过计算。**', '',
        '**红色数字 = recv_buffer_1（框架 slot0）；蓝色数字 = recv_buffer_2（slot1）。** 按该 rank 升序 fetch 列表的序号 j 取 j%2，与 layer ID 的奇偶无关。buffer 分配来自当前双 buffer 调度规则推导，并非从 trace 观测到的通道号。', '',
        '横轴是 0–63 的层号，不是通信启动时间。首个 fetch 的数据可能在上一 forward 尾部准备；图不能用于断言各 rank 同步推进或估算实际重叠耗时。owner 层（layer_id%8==rank）恒常驻，也画成 C。', '',
        '同一 rank 的三种分布紧挨排列，统一层号坐标和颜色，便于直接比较位置。baseline 各 rank 完全相同，在图顶端用一行全 C 表示。', '',
        '![各 rank 的三种分布总览](figures/layout_comparison.svg)', '',
        '[打开完整大图](figures/layout_comparison.svg) · [baseline 单独图](figures/layout_baseline.svg)', '']
    family_text = {
        'single_uniform': '固定单源、近均匀分布。每个源仅有一个接收方，可避免多个接收方争抢同一源的出口。',
        'single_tail': '固定单源，后续 fetch 层更靠前，尾部留出更多计算层；前段窗口相应缩短。',
        'multi_uniform': '近均匀分布，按 fetch 顺序轮换源。逻辑一轮总供给量均衡，但同一源会被多个接收方使用，异步进度下仍可能争用。',
    }
    for name in report['business_ranking']:
        plan = report['layouts'][name]
        lines += [f'### {name}', '', family_text.get(plan['family'], '按完整 fetch-plan 描绘，不假定通信时序。'), '',
            f'[单独查看 {name} 分布图](figures/layout_{name}.svg)', '',
            '不支持图片时可读下方文本；每 8 层用空格分组，层号仍连续：', '', '```text']
        for rank in plan['ranks']:
            cells = [c['symbol'] for c in rank['cells']]
            lines.append(f'rank {rank["rank"]}: ' + ' '.join(''.join(cells[i:i+8]) for i in range(0, len(cells), 8)))
        lines += ['```', '', '| rank | fetch layer IDs | 源 rank 顺序 | recv buffer 顺序 | 最后 fetch 后的常驻层数 |',
                  '| ---: | --- | --- | --- | ---: |']
        for r in plan['ranks']:
            lines.append(f'| {r["rank"]} | {r["fetch_layers"]} | {r["source_ranks"]} | {r["recv_buffers"]} | {r["trailing_resident_layers"]} |')
        lines += ['', '| 源 rank | 每逻辑轮供给层数 | 不同接收方数量 |', '| ---: | ---: | ---: |']
        for source in range(plan['world_size']):
            lines.append(f'| {source} | {plan["source_outgoing_layer_counts"][source]} | {plan["receivers_per_source"][source]} |')
        lines += ['', '逻辑轮表示每个接收 rank 各完成一次 forward；独立服务速度不同，不等于固定时间内实测出口流量。源/目标 HBM、同时收发等竞争不能由布局图排除。', '',
                  f'[完整可执行 plan](plans/{name}.json)', '']
    lines += retest_section(report, out, retest_python)
    lines += ['## 7. 交付与结论边界', '',
        '- 上游 decode 排名：`' + ' → '.join(report['input_ranking']) + '`。',
        '- 本轮业务排名：`' + ' → '.join(report['business_ranking']) + '`；不用上游文件名前缀推断业务排名。',
        '- 业务输出吞吐不能与 distribution_opt 的匹配后 decode forward 吞吐混用。',
        '- KV 回退已计入完整业务耗时；有回退的配置不能标成无回退稳定运行。',
        '- 所有候选均与 best3 原文件及运行时 resolved layout 核对；owner 恒常驻。',
        '- 原始实验结束时全部服务组已清理。报告重放没有启动或停止任何 GPU 进程。',
        '- 不覆盖历史 golden，不按期望收益改结果；无收益时保留 baseline。', '',
        '[结构化标准报告](summary.json) · [布局数据与流量矩阵](layouts.json) · [冻结证据清单](evidence/manifest.json)', '']
    (out / 'report.md').write_text('\n'.join(lines))
