"""Pure analysis, legal plans and the agreed three-failure stopping rule."""
from __future__ import annotations
import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[int((len(values) - 1) * q)]


def make_plan(layers, world, count):
    if layers % world or count < 2 or count % 2 or count > layers - layers // world:
        raise ValueError('Need positive even non-owner fetch count and equal owner layer counts')
    fetch = {}
    for rank in range(world):
        owners = [(rank + 1 + j % (world - 1)) % world for j in range(count)]
        quotas = collections.Counter(owners)
        selected = []
        for owner, quota in quotas.items():
            eligible = list(range(owner, layers, world))
            selected.extend(eligible[(2 * j + 1) * len(eligible) // (2 * quota)] for j in range(quota))
        if len(set(selected)) != count or any(l % world == rank for l in selected):
            raise ValueError('Invalid generated plan')
        fetch[str(rank)] = sorted(selected)
    return dict(meta=dict(dp_size=world, num_layers=layers, seed='balanced_owner_midpoint_v1'), fetch_layers=fetch)


def summarize_member(rows, trial, thresholds):
    retraction_events = sum(r['count'] for r in rows if r.get('kind') == 'retraction' and r.get('trial') == trial)
    rows = [r for r in rows if r.get('kind') == 'decode' and r.get('trial') == trial
            and r.get('occurrence', 0) >= thresholds['warmup_decode_steps']]
    if not rows:
        return dict(valid=False, reasons=['no_decode_samples'])
    queued = [r for r in rows if r['waiting'] > 0]
    histogram = collections.Counter(r['batch_size'] for r in queued)
    minimum = max(thresholds['min_samples_at_boundary'], math.ceil(len(queued) * thresholds['min_boundary_fraction']))
    supported = [b for b, samples in histogram.items() if samples >= minimum]
    boundary = max(supported, default=None)
    reasons = []
    if len(queued) < thresholds['min_queued_samples'] or boundary is None:
        reasons.append('insufficient_queued_boundary_samples')
    if all('retracted_since_trial_start' in r for r in rows):
        retract = max(r['retracted_since_trial_start'] for r in rows)
    else:
        # Legacy evidence used the scheduler's last-retraction metric. Its
        # observed delta must be cross-checked against the archived worker log.
        retract = max(r['retracted_total'] for r in rows) - min(r['retracted_total'] for r in rows)
    retract = max(retract, retraction_events)
    if retract:
        reasons.append('request_retraction')
    at_boundary = [r for r in queued if r['batch_size'] == boundary]
    if any(not r['cuda_graph'] for r in at_boundary):
        reasons.append('graph_not_used_at_boundary')
    contexts = [s for r in at_boundary for s in r['seq_lens']]
    available = [r['pool']['full_available_size'] + r['pool']['full_evictable_size'] for r in at_boundary]
    kv_peak = max((r['pool']['full_token_usage'] for r in at_boundary), default=0)
    # Evidence of a workload-specific operating boundary, NOT exact marginal
    # admission math: queued requests' prefix matching may still change demand.
    kv_pressure = bool(contexts and (kv_peak >= thresholds['min_kv_usage']
                       or quantile(available, .1) < quantile(contexts, .1)))
    if not kv_pressure:
        reasons.append('kv_pressure_not_observed')
    if boundary and boundary >= min(r['max_running_requests'] for r in rows):
        reasons.append('request_limit_reached')
    times = [r['forward_ms'] for r in at_boundary]
    if any(not math.isfinite(t) or t <= 0 for t in times):
        reasons.append('invalid_forward_timing')
    return dict(valid=not reasons, reasons=reasons, batch=boundary,
        decode_samples=len(rows), queued_samples=len(queued), boundary_samples=len(at_boundary),
        batch_histogram=dict(sorted(histogram.items())), batch_p50=quantile([r['batch_size'] for r in rows], .5),
        batch_p95=quantile([r['batch_size'] for r in rows], .95), batch_max=max(r['batch_size'] for r in rows),
        graph_batches=sorted({r['executed_batch'] for r in at_boundary}),
        final_kv_tokens=rows[0]['max_total_tokens'], active_kv_peak=kv_peak,
        free_plus_evictable_p10=quantile(available, .1), context_p10=quantile(contexts, .1),
        context_p50=quantile(contexts, .5), context_p90=quantile(contexts, .9), retract_delta=retract,
        forward_ms_p50=quantile(times, .5), forward_ms_p95=quantile(times, .95),
        interpretation='Supported boundary under this fixed workload and scheduler, not an arbitrary-mixture hardware maximum')


def confirm_capacity(trials, world, max_batch_variation=0):
    """Confirm a repeatable operating ceiling; retain routing variation explicitly."""
    if len(trials) < 2:
        return dict(valid=False, reasons=['need_two_pressure_levels'])
    a, b = trials[-2:]
    reasons = []
    if a['concurrency'] >= b['concurrency']:
        reasons.append('pressure_did_not_increase')
    for t in (a, b):
        if t.get('returncode') != 0 or not t.get('all_requests_succeeded'):
            reasons.append('incomplete_or_failed_requests')
        if len(t['members']) != world or not all(m['valid'] for m in t['members']):
            reasons.append('member_capacity_evidence_incomplete')
    if reasons:
        return dict(valid=False, reasons=sorted(set(reasons)))
    previous = [m['batch'] for m in a['members']]
    current = [m['batch'] for m in b['members']]
    if (max(previous) != max(current)
            or any(abs(x-y)>max_batch_variation for x,y in zip(previous,current))):
        return dict(valid=False, reasons=['batch_boundary_changed_with_pressure'])
    batches = [max(x,y) for x,y in zip(previous,current)]
    if any(batch >= a['concurrency'] / world for batch in batches):
        return dict(valid=False, reasons=['lower_pressure_may_limit_batch'])
    return dict(valid=True, reasons=[], batches=batches,
                batch_intervals=[[min(x,y),max(x,y)] for x,y in zip(previous,current)],
                selection='measured interval upper endpoint for optimistic screening; not simultaneous observed group batch',
                evidence_trials=[a['trial'], b['trial']],
                final_kv_tokens=[m['final_kv_tokens'] for m in b['members']])


def screening_point(count, batches, baseline, layer_bytes, bandwidth, balanced_bandwidth):
    if count <= 0 or count % 2 or len(batches) != len(baseline['batches']):
        raise ValueError('Invalid candidate point')
    payload = count * layer_bytes
    comm_ms = payload / bandwidth * 1000
    origin_ms = baseline['forward_ms']
    latency = [max(t, comm_ms) for t in origin_ms]
    q = sum(1000 * b / t for b, t in zip(batches, latency))
    origin_q = sum(1000 * b / t for b, t in zip(baseline['batches'], origin_ms))
    # Generalization to independent services: all members must be in the
    # reference communication-dominated region before counting a failure.
    dominated = all(comm_ms >= t for t in origin_ms)
    return dict(fetch_count=count, batches=batches, receive_bytes_per_forward=payload,
        structural_net_saving_bytes=(count - 2) * layer_bytes,
        communication_ms_reference=comm_ms, reference_forward_ms=latency,
        optimistic_tokens_per_second=q, baseline_tokens_per_second=origin_q,
        relative_gain=q / origin_q - 1, exceeds_baseline=q > origin_q,
        communication_dominated=dominated,
        balanced_reference_tokens_per_second=sum(1000 * b / max(t, payload / balanced_bandwidth * 1000)
                                                for b, t in zip(batches, origin_ms)),
        decision='retain' if q > origin_q else 'screen_out_reference',
        interpretation='Empirical optimistic reference, not measured SIDP throughput or a proven bound')


def scan_decisions(points, legal_counts, patience=3):
    if patience != 3:
        raise ValueError('This SOP fixes early-stop patience to three')
    failures, history = 0, []
    by_count = {p['fetch_count']: p for p in points}
    if len(by_count) != len(points) or not set(by_count).issubset(legal_counts):
        raise ValueError('Duplicate or illegal candidate counts')
    for n in legal_counts:
        if n not in by_count:
            return dict(stop=False, reason='next_unmeasured', next_count=n, consecutive_failures=failures, history=history)
        p = by_count[n]
        if not p.get('capacity_valid', False):
            return dict(stop=True, reason='capacity_unresolved', next_count=n, consecutive_failures=failures, history=history)
        failures = failures + 1 if p['communication_dominated'] and not p['exceeds_baseline'] else 0
        history.append(dict(fetch_count=n, consecutive_failures=failures))
        if failures == patience:
            return dict(stop=True, reason='three_consecutive_reference_failures', next_count=None,
                        consecutive_failures=failures, history=history,
                        untested_counts=[v for v in legal_counts if v > n])
    return dict(stop=True, reason='legal_range_exhausted', next_count=None, consecutive_failures=failures, history=history)


def report(run, config, baseline, points, decision):
    products = Path(run) / 'products'
    retained = [p['fetch_count'] for p in points if p.get('decision') == 'retain']
    untested = [n for n in config['search']['fetch_counts'] if n not in {p['fetch_count'] for p in points}]
    complete = decision['reason'] in ('three_consecutive_reference_failures', 'legal_range_exhausted')
    write(products / 'baseline.json', baseline)
    write(products / 'candidates.json', dict(points=points, decision=decision,
          retained_counts=retained, untested_counts=untested, search_complete=complete,
          not_a_global_optimum_proof=True))
    write(products / 'evidence.json', dict(config_sha256=sha(Path(run) / 'task_config.input.yaml'),
          report_source_sha256=sha(__file__),
          bandwidth_sha256=sha(Path(run) / 'inputs/bandwidth.json'),
          environment=read(Path(run) / 'environment.json'),
          points=[dict(fetch_count=p['fetch_count'], evidence=f'n{p["fetch_count"]:02d}/capacity.json') for p in points]))
    with (products / 'candidates.csv').open('w') as f:
        keys=['fetch_count','batches','batch_intervals','capacity_valid','communication_ms_reference','optimistic_tokens_per_second',
              'baseline_tokens_per_second','relative_gain','communication_dominated','decision']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(points)
    lines=['# 待通信 layer 数量候补', '', f'当前状态：`{decision["reason"]}`；筛选完成：{complete}。',
           f'已保留：{retained}；未测层数：{untested}；连续失败计数：{decision.get("consecutive_failures",0)}。',
           '保留 router、真实多模态请求、EOS、原生 CUDA Graph；每个非零层数使用同一规则生成的合法初始分布。',
           '容量为本次工作负载下经不同压力确认的运行边界；吞吐列为通信预算参考，不是最佳分布或真实 SIDP 吞吐。', '',
           f'原生各卡 B 区间：{baseline.get("batch_intervals")}；选取上沿：{baseline["batches"]}。',
           f'在所选 B 下实测的 decode forward 参考 ms：{[round(t,3) for t in baseline["forward_ms"]]}。',
           '允许的跨轮逐卡边界波动由 max_batch_variation 控制；两轮整组最高边界必须相同。上沿并不表示各卡曾同时达到这些 B。',
           '', '| n/卡 | 逐卡实测 B 区间（筛选取上沿） | 纯通信参考 ms | 乐观总 token/s | 相对原生 | 决策 |',
           '|---:|---|---:|---:|---:|---|']
    for p in points:
        if p.get('capacity_valid'):
            lines.append(f'| {p["fetch_count"]} | {p.get("batch_intervals",p["batches"])} | {p["communication_ms_reference"]:.3f} | '
                         f'{p["optimistic_tokens_per_second"]:.2f} | {p["relative_gain"]:.2%} | {p["decision"]} |')
        else:
            lines.append(f'| {p["fetch_count"]} | 未确认 | — | — | — | 证据不足，不计入三连败 |')
    lines += ['', '![容量与通信预算](curves.svg)', '',
              '进入通信主导参考区后，连续三个有效候补不超过原生才经验早停；成功点清零，通信可覆盖区不累计。',
              '剩余未测层数不宣称无收益。容量证据不足先补测/记录未完成；不以初始分布的慢 decode 排除整个层数。',
              '请求总耗时包含 prefill，仅作为运行诊断；筛选使用 decode forward 的 Event 时间。',
              '每个 n 的 server_info、trace、trial、实际命令和 capacity.json 位于运行目录；输入版本见 evidence.json。']
    (products/'report.md').write_text('\n'.join(lines)+'\n')
    draw_svg(products/'curves.svg', baseline, points)


def draw_svg(path, baseline, points):
    # Standalone plot without installing runtime visualization dependencies.
    valid=[p for p in points if p.get('capacity_valid')]
    panels=[('Measured batch interval (lower / upper across ranks)', [0]+[p['fetch_count'] for p in valid],
             [[min(v[0] for v in baseline.get('batch_intervals',[[b,b] for b in baseline['batches']]))]+
              [min(v[0] for v in p.get('batch_intervals',[[b,b] for b in p['batches']])) for p in valid],
              [max(baseline['batches'])]+[max(p['batches']) for p in valid]]),
            ('Communication reference (ms)', [p['fetch_count'] for p in valid],
             [[p['communication_ms_reference'] for p in valid]]),
            ('Optimistic group token/s (blue), baseline (orange)', [0]+[p['fetch_count'] for p in valid],
             [[sum(1000*b/t for b,t in zip(baseline['batches'],baseline['forward_ms']))]+[p['optimistic_tokens_per_second'] for p in valid]])]
    elements=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="930" viewBox="0 0 1000 930">',
              '<rect width="1000" height="930" fill="white"/>']
    for i,(title,xs,series) in enumerate(panels):
        top=40+i*295;values=[v for s in series for v in s];ymax=max(values+[1])*1.12;xmax=max(xs+[2])
        xy=lambda x,y:(70+870*x/xmax,top+225-190*y/ymax)
        elements += [f'<text x="70" y="{top}" font-family="sans-serif" font-size="17">{title}</text>',
                     f'<path d="M70,{top+20} V{top+225} H950" fill="none" stroke="#444"/>']
        for j in range(5):
            y=ymax*j/4;_,py=xy(0,y)
            elements.append(f'<text x="8" y="{py:.1f}" font-family="sans-serif" font-size="12">{y:.1f}</text>')
        if i==2:
            y=series[0][0];_,py=xy(0,y)
            elements.append(f'<path d="M70,{py:.2f} H950" stroke="#e58a20" stroke-dasharray="5,4"/>')
        for j,ys in enumerate(series):
            coords=' '.join(f'{xy(x,y)[0]:.2f},{xy(x,y)[1]:.2f}' for x,y in zip(xs,ys))
            color=['#2266aa','#e58a20'][j%2]
            elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x,y in zip(xs,ys):
                px,py=xy(x,y);elements.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{color}"/>')
        for x in xs:
            px,_=xy(x,0);elements.append(f'<text x="{px-4:.1f}" y="{top+245}" font-family="sans-serif" font-size="11">{x}</text>')
        elements.append(f'<text x="440" y="{top+270}" font-family="sans-serif" font-size="12">fetch layers per rank</text>')
    path.write_text('\n'.join(elements+['</svg>'])+'\n')
