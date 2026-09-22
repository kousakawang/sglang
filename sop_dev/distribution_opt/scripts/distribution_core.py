"""Legal whole-group layouts and transparent decode-only comparison (no GPU imports)."""
from __future__ import annotations
import collections
import copy
import hashlib
import html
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
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FAMILIES = ('single_uniform', 'single_tail', 'multi_uniform', 'multi_pairs')


def validate_plan(plan, layers, world, count):
    if layers % world or count < 2 or count % 2:
        raise ValueError('Equal owner sets and positive even fetch counts required')
    if set(plan['fetch_layers']) != {str(r) for r in range(world)}:
        raise ValueError('Plan must cover every rank')
    matrix = [[0] * world for _ in range(world)]
    for r in range(world):
        row = plan['fetch_layers'][str(r)]
        if len(row) != count or row != sorted(set(row)):
            raise ValueError('Sorted, distinct, equal-count layers required')
        if any(type(l) is not int or not 0 <= l < layers or l % world == r for l in row):
            raise ValueError('Out of range or own owner layer')
        for l in row:
            matrix[r][l % world] += 1
    outgoing = [sum(row[o] for row in matrix) for o in range(world)]
    if outgoing != [count] * world:
        raise ValueError('Source payloads must be balanced per logical group round')
    return dict(receiver_to_owner_layer_counts=matrix, outgoing_layer_counts=outgoing,
                receivers_per_owner=[sum(row[o] > 0 for row in matrix) for o in range(world)])


def make_plan(layers, world, count, family):
    if family not in FAMILIES or layers % world or count > layers // world:
        raise ValueError('Family requires enough layers per fixed owner')
    slots = layers // world
    fetch = {}
    for r in range(world):
        if family.startswith('single_'):
            width = slots if family == 'single_uniform' else slots - 1
            row = [world * (j * width // count) + (r + 1) % world for j in range(count)]
        elif family == 'multi_uniform':
            # Each j gives a no-self source permutation, so total supply is balanced.
            if count >= world:
                raise ValueError('This rotating-source generator requires count < world')
            row = [world * (j * slots // count) + (r + 1 + j) % world for j in range(count)]
        else:
            if count >= world:
                raise ValueError('Pair generator requires count < world')
            row = [world * (p * slots // (count // 2)) + (r + 1 + 2*p + k) % world
                   for p in range(count // 2) for k in (0, 1)]
        fetch[str(r)] = sorted(row)
    plan = dict(meta=dict(dp_size=world, num_layers=layers, family=family,
                          fetch_count=count, owner_rule='layer_id % world',
                          note='Complete static plan; compute/DMA/Event/coord_none, two slots'),
                fetch_layers=fetch)
    validate_plan(plan, layers, world, count)
    return plan


def spacing_check(plan):
    """Geometry only; adjacent fetches are not proof of a compute stall."""
    m = plan['meta']; layers, world, count = m['num_layers'], m['dp_size'], m['fetch_count']
    validate_plan(plan, layers, world, count)
    rows = []
    for rank in range(world):
        f = plan['fetch_layers'][str(rank)]
        rows.append(dict(rank=rank, adjacent_pairs=[[a,b] for a,b in zip(f,f[1:]) if b-a == 1],
            consecutive_layer_gaps=[b-a for a,b in zip(f,f[1:])],
            same_buffer_layer_gaps=[f[j]-f[j-2] for j in range(2,count)],
            first_fetch=f[0], second_fetch=f[1], penultimate_fetch=f[-2], last_fetch=f[-1],
            layers_after_last_fetch=layers-1-f[-1], layers_after_penultimate_fetch=layers-1-f[-2]))
    return dict(flagged_ranks=[r['rank'] for r in rows if r['adjacent_pairs']], per_rank=rows,
                scope='Static layer gaps, not measured overlap. j is prefetched after j-2; next-forward f0 after the penultimate fetch.')


def _repair_row(original, layers, world):
    """Maximize a feasible minimum gap, then minimize edits, distance, gap squares.

    Dynamic programming keeps the best prefix ending at each layer. Endpoints
    and the source at each fetch ordinal are fixed, so traffic and slots persist.
    """
    ceiling = (original[-1]-original[0]) // (len(original)-1)
    for gap in range(ceiling, 1, -1):
        states = {original[0]: (0, 0, 0, (original[0],))}
        for j, old in enumerate(original[1:], 1):
            candidates = [old] if j == len(original)-1 else range(old % world, layers, world)
            following = {}
            for layer in candidates:
                choices = [(score[0]+(layer != old), score[1]+abs(layer-old),
                            score[2]+(layer-previous)**2, score[3]+(layer,))
                           for previous,score in states.items() if layer-previous >= gap]
                if choices: following[layer] = min(choices)
            states = following
            if not states: break
        if states: return list(min(states.values())[3])
    return None


def repair_adjacent_fetches(plan):
    """Offer a separate candidate; never mutate or reject the original plan."""
    before = spacing_check(plan)
    audit = dict(before=before, changed_positions=[], status='no_adjacent_fetches')
    if not before['flagged_ranks']: return None, audit
    repaired = copy.deepcopy(plan); m = plan['meta']
    for rank in before['flagged_ranks']:
        old = plan['fetch_layers'][str(rank)]
        row = _repair_row(old, m['num_layers'], m['dp_size'])
        if row is None:
            audit.update(status='no_feasible_repair', infeasible_rank=rank, changed_positions=[])
            return None, audit
        repaired['fetch_layers'][str(rank)] = row
        audit['changed_positions'].extend(dict(rank=rank, ordinal=j, before=a, after=b)
            for j,(a,b) in enumerate(zip(old,row)) if a != b)
    family = 'multi_gap_repaired' if m['family'] == 'multi_uniform' else m['family']+'_gap_repaired'
    repaired['meta'].update(family=family, parent_family=m['family'],
        note='Additional spacing candidate; preserve endpoints, owner sequence, count and buffers; not presumed faster')
    audit.update(status='candidate_generated', after=spacing_check(repaired))
    return repaired, audit


def gap_repair_settings(settings):
    """Absent setting preserves legacy catalogues; new task templates opt in."""
    if settings is None: return dict(enabled=False, families=['multi_uniform'])
    if (not isinstance(settings,dict) or set(settings)-{'enabled','families'}
        or type(settings.get('enabled')) is not bool
        or settings.get('families', ['multi_uniform']) != ['multi_uniform']):
        raise ValueError('gap_repair requires enabled: true/false and families: [multi_uniform]')
    return dict(enabled=settings['enabled'], families=settings.get('families',['multi_uniform']))


def make_candidates(layers, world, counts, families=FAMILIES, gap_repair=None):
    """Four base patterns plus opt-in, deduplicated spacing-repair proposals."""
    settings = gap_repair_settings(gap_repair)
    plans = {f'n{n:02d}_{family}':make_plan(layers,world,n,family) for n in counts for family in families}
    seen = {json.dumps(p['fetch_layers'],sort_keys=True):name for name,p in plans.items()}
    if len(seen) != len(plans): raise ValueError('Duplicate base layouts')
    checks = {}
    for name,plan in list(plans.items()):
        check = dict(before=spacing_check(plan), changed_positions=[])
        checks[name] = check
        if not settings['enabled']:
            check['status'] = 'repair_disabled'; continue
        if plan['meta']['family'] not in settings['families']:
            check['status'] = 'retained_control_family'; continue
        repaired, audit = repair_adjacent_fetches(plan); check.update(audit)
        if repaired is None: continue
        key = json.dumps(repaired['fetch_layers'],sort_keys=True)
        if key in seen:
            check.update(status='duplicate_repair', duplicate_of=seen[key]); continue
        variant = f'n{plan["meta"]["fetch_count"]:02d}_{repaired["meta"]["family"]}'
        plans[variant] = repaired; seen[key] = variant; check['candidate'] = variant
    return plans, dict(settings=settings, checks=checks,
        rule='Flag adjacent layer IDs. In flagged ranks preserve endpoints and ordinal owners; maximize feasible min gap, then minimize edits/distance/gap squares. Keep originals, including intentional multi_pairs.')


def ideal_forward_ms(fetch, layers, layer_ms, copy_ms):
    """Dependency proxy only: uniform compute, serial DMA, no HBM contention.

    f0 is resident, f1 is released at begin. Compute fj releases DMA f(j+2).
    Penultimate fetched FFN releases next f0; end_forward joins the DMA tail.
    This is a proposal annotation, never a substitute for real model timings.
    """
    if layer_ms <= 0 or copy_ms <= 0:
        raise ValueError('Positive durations required')
    compute, dma = 0., copy_ms
    ready = {1: dma}
    index = {layer: j for j, layer in enumerate(fetch)}
    for layer in range(layers):
        if layer in index:
            j = index[layer]
            if j:
                compute = max(compute, ready[j])
        compute += layer_ms
        if layer in index:
            j = index[layer]
            if j + 2 < len(fetch):
                dma = max(dma, compute) + copy_ms
                ready[j + 2] = dma
            elif j == len(fetch) - 2:
                dma = max(dma, compute) + copy_ms
    return max(compute, dma)


def describe_plan(plan, layer_bytes, origin_ms, bandwidth):
    meta = plan['meta']; layers = meta['num_layers']; world = meta['dp_size']; n = meta['fetch_count']
    stats = validate_plan(plan, layers, world, n)
    stats.update(receive_bytes_per_forward=n*layer_bytes,
                 net_weight_saving_bytes=(n-2)*layer_bytes,
                 source_bytes_per_logical_round=[n*layer_bytes]*world,
                 pure_dma_reference_ms=n*layer_bytes/bandwidth*1000,
                 per_rank=[])
    for r in range(world):
        f = plan['fetch_layers'][str(r)]
        stats['per_rank'].append(dict(rank=r, fetch_layers=f, owners=[l % world for l in f],
            first=f[0], tail_resident_layers=layers-1-f[-1],
            cyclic_layer_gaps=[b-a for a,b in zip(f,f[1:])]+[layers+f[0]-f[-1]],
            ideal_dependency_forward_ms=ideal_forward_ms(f,layers,origin_ms/layers,layer_bytes/bandwidth*1000)))
    stats['proxy_limit'] = 'Uniform layer compute and uncontended DMA; not a timing prediction or performance upper bound'
    return stats


def trace_rows(directory, rank):
    rows = []
    for p in sorted((Path(directory)/f'probe_{rank}').glob('trace.*.jsonl')):
        for line in p.read_text().splitlines():
            rows.append(json.loads(line))
    return rows


def reduce_trial(directory, trial, c):
    """Retain compact sufficient statistics including contexts and actual Graph batch."""
    records = []
    rules = c['measurement']
    for rank in range(len(c['deployment']['gpu_groups'])):
        rows = [r for r in trace_rows(directory,rank) if r.get('trial') == trial]
        retract = sum(r['count'] for r in rows if r.get('kind') == 'retraction')
        all_decode = [r for r in rows if r.get('kind') == 'decode']
        retract = max([retract]+[r.get('retracted_since_trial_start',0) for r in all_decode])
        selected = [r for r in all_decode if r['occurrence'] >= rules['warmup_decode_steps'] and r['waiting'] > 0]
        strata = collections.defaultdict(list)
        for r in selected:
            if not math.isfinite(r['forward_ms']) or r['forward_ms'] <= 0:
                raise ValueError('Invalid CUDA event duration')
            bucket = int(statistics.mean(r['seq_lens']) // rules['context_bucket_tokens'])
            strata[(r['batch_size'],r['executed_batch'],bucket)].append(r)
        reasons = []
        if len(selected) < rules['min_samples_per_rank']: reasons.append('insufficient_queued_samples')
        if retract: reasons.append('request_retraction')
        if any(not r['cuda_graph'] for r in selected): reasons.append('non_graph_decode')
        cells = []
        for key, rr in sorted(strata.items()):
            cells.append(dict(key=list(key), samples=len(rr), sum_forward_ms=sum(r['forward_ms'] for r in rr),
                sum_batch=sum(r['batch_size'] for r in rr),
                mean_context=statistics.mean(s for r in rr for s in r['seq_lens'])))
        total_ms = sum(r['forward_ms'] for r in selected)
        records.append(dict(rank=rank, valid=not reasons, reasons=reasons, retractions=retract,
            samples=len(selected), all_decode_samples=len(all_decode), strata=cells,
            batch_histogram=dict(sorted(collections.Counter(r['batch_size'] for r in selected).items())),
            graph_batches=sorted(set(r['executed_batch'] for r in selected)),
            forward_ms_mean=total_ms/len(selected) if selected else None,
            forward_tokens_per_second=1000*sum(r['batch_size'] for r in selected)/total_ms if total_ms else None,
            final_kv_tokens=all_decode[0]['max_total_tokens'] if all_decode else None))
    return dict(valid=all(r['valid'] for r in records), members=records,
        group_decode_forward_tokens_per_second=sum(r['forward_tokens_per_second'] or 0 for r in records),
        definition='sum_rank(1000 * sum(actual_batch) / sum(CUDA forward_ms)) over queued real decode samples; excludes prefill and inter-forward gaps; not wall-clock business throughput')


def matched_comparison(variants, rules):
    """Within one count, use common actual B / Graph B / context strata.

    Pool devices for this diagnostic and disclose that explicitly. Primary rank
    scores above still weight every physical GPU separately. Equal trial weights
    prevent faster trials with more samples from setting the reference mix.
    """
    trials = []
    for name, result in variants.items():
        for t in result['trials']:
            cells = collections.defaultdict(lambda: [0,0.])
            for member in t['decode']['members']:
                for s in member['strata']:
                    key = tuple(s['key']); cells[key][0] += s['samples']; cells[key][1] += s['sum_forward_ms']
            trials.append((name,t['trial'],dict(cells)))
    if not trials: return dict(valid=False,reason='no_trials')
    common = set.intersection(*[{k for k,v in cells.items() if v[0] >= rules['min_common_stratum_samples']}
                                for _,_,cells in trials])
    if not common: return dict(valid=False,reason='no_common_batch_context_support')
    common = sorted(common)
    weights = {k:statistics.mean(cells[k][0]/sum(cells[x][0] for x in common) for _,_,cells in trials) for k in common}
    measured = collections.defaultdict(list)
    coverages = []
    for name,trial,cells in trials:
        coverage = sum(cells[k][0] for k in common)/sum(v[0] for v in cells.values())
        coverages.append(coverage)
        ms = sum(weights[k]*cells[k][1]/cells[k][0] for k in common)
        b = sum(weights[k]*k[0] for k in common)
        measured[name].append(dict(trial=trial,coverage=coverage,weighted_forward_ms=ms,
                                   normalized_group_token_s=8*1000*b/ms))
    return dict(valid=min(coverages) >= rules['min_common_coverage'],
        reason='matched_support' if min(coverages) >= rules['min_common_coverage'] else 'low_common_coverage',
        common_strata=[dict(key=list(k),weight=weights[k]) for k in common],
        device_pooling=True, context_bucket_tokens=rules['context_bucket_tokens'],
        minimum_coverage=min(coverages), results=dict(measured),
        scope='Same-count diagnostic with GPUs pooled; finite context buckets do not guarantee identical requests or memory-bandwidth contention')


def aggregate(result):
    qs = [t['decode']['group_decode_forward_tokens_per_second'] for t in result['trials']]
    return dict(valid=result.get('completed',False) and all(t['decode']['valid'] and t['all_requests_succeeded'] and t['returncode']==0 for t in result['trials']),
                mean=statistics.mean(qs), minimum=min(qs), maximum=max(qs),
                relative_range=(max(qs)-min(qs))/statistics.mean(qs),
                trials=len(qs), retractions=sum(m['retractions'] for t in result['trials'] for m in t['decode']['members']))


def selection_scores(scores, matched):
    """Compare placements under a common workload mix per count, never raw B mixture luck."""
    selected={}
    for group in matched.values():
        for name,rows in group.get('results',{}).items():
            values=[r['normalized_group_token_s'] for r in rows]
            selected[name]=dict(valid=scores[name]['valid'] and group['valid'],
                mean=statistics.mean(values),minimum=min(values),maximum=max(values),
                relative_range=(max(values)-min(values))/statistics.mean(values),
                trials=len(values),retractions=scores[name]['retractions'],
                minimum_common_coverage=min(r['coverage'] for r in rows))
    return selected


def report(run):
    run=Path(run); c=read(run/'task_config.resolved.json'); catalogue=read(run/'catalogue.json')
    results={p.parent.name:read(p) for p in run.glob('*/result.json')}
    scores={name:aggregate(r) for name,r in results.items() if r.get('trials')}
    raw_ranked=sorted([name for name in scores if name!='baseline' and scores[name]['valid']],key=lambda n:(-scores[n]['mean'],n))
    matched={str(n):matched_comparison({name:r for name,r in results.items() if name.startswith(f'n{n:02d}_') and scores[name]['valid']},c['measurement']) for n in c['search']['fetch_counts']}
    matched['baseline']=matched_comparison({'baseline':results['baseline']} if scores.get('baseline',{}).get('valid') else {},c['measurement'])
    selected=selection_scores(scores,matched)
    ranked=sorted([name for name,s in selected.items() if name!='baseline' and s['valid']],key=lambda n:(-selected[n]['mean'],n))
    complete=(set(results)==set(catalogue['execution_order']) and all(r.get('completed') and len(r['trials'])==c['measurement']['repetitions'] for r in results.values()))
    ready=complete and len(ranked)>=3 and all(name in selected and selected[name]['valid'] for name in raw_ranked)
    data=dict(complete=complete,selection_ready=ready,scores=scores,selection_scores=selected,
              raw_ranking=raw_ranked,ranking=ranked,top3=ranked[:3] if ready else [],matched=matched,
              metric='Within-count B/Graph/context standardized decode-forward rate; not end-to-end throughput',
              selection='Matched per-count workload mixture, mean of repetitions. Baseline matched within its own repeats. Different counts retain their measured B mixtures; near-ties need final business validation',
              analysis_revision='v2: raw rates retained; common-input rates rank placements to remove observed batch-mixture confounding')
    out=run/'products'; write(out/'ranking.json',data)
    write(out/'evidence.json',dict(environment='../environment.json',config='../task_config.resolved.json',
        catalogue='../catalogue.json',result_sha256={name:sha(run/name/'result.json') for name in results},
        analysis_source_sha256=sha(__file__)))
    top=out/'top3'; top.mkdir(exist_ok=True)
    for p in top.glob('*.json'): p.unlink()
    for i,name in enumerate(data['top3'],1): write(top/f'{i}_{name}.json',read(run/'plans'/f'{name}.json'))
    baseline=selected.get('baseline',{}).get('mean')
    lines=['# SIDP 分布搜索实测报告','',f'完整运行：`{complete}`。候选层数：{c["search"]["fetch_counts"]}。',
        '','正式排序：同数量各方案在公共实际 B / Graph B / 平均上下文桶上使用相同权重，计算 `8 × 1000 × 加权B / 加权forward_ms`，再对重复轮取均值。',
        '原始指标另保留为各卡 `1000 × Σ实际 batch / ΣGPU decode forward ms` 之和，避免丢失真实请求观测。',
        '只采集真实请求中队列非空、超过启动预热步数的 decode；CUDA Event 包含 SIDP 等待及尾部通信。',
        '这个指标用于筛选 decode 排布，排除了 prefill 和 forward 间调度空隙，不是整组端到端墙钟吞吐。',
        '相同层数的 B / Graph padding B / 平均上下文桶匹配对照见 ranking.json；不把粗桶匹配当作完全相同的输入。',
        '','| 配置 | 匹配后 token/s 均值 | 匹配后重复范围 | 原始 token/s 均值 | 相对匹配后原生 | KV 回退次数 | 有效 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for name in ['baseline',*sorted(n for n in scores if n!='baseline')]:
        if name not in scores: continue
        raw=scores[name]; s=selected.get(name)
        if s:
            gain=f'{s["mean"]/baseline-1:+.2%}' if baseline else '—'
            lines.append(f'| {name} | {s["mean"]:.2f} | {s["minimum"]:.2f}–{s["maximum"]:.2f} | {raw["mean"]:.2f} | {gain} | {raw["retractions"]} | {s["valid"]} |')
        else:
            lines.append(f'| {name} | — | — | {raw["mean"]:.2f} | — | {raw["retractions"]} | False |')
    lines += ['','![实测分布对比](comparison.svg)','',f'进入最终真实业务验证的三套完整 plan：{", ".join(data["top3"]) or "尚未完成"}。',
        '每个 plan 包含全部 8 个 rank；不拼接不同实验中的逐卡赢家。所有重复均须成功、各卡样本足够、Graph 生效且无 KV 回退才能入选。',
        '同层数的公共样本覆盖不足时不退回原始混合指标硬排前三。跨层数保留各自实测 B 混合，不能将该标准化指标当成同时发生的整组吞吐。',
        '','缓存策略：每轮先清空 radix cache，再让同一批真实请求自然产生共享前缀命中；不是预热到固定命中状态。',
        '请求输入、EOS、生成参数保持不变。HTTP 成功仅证明可完成性能测试，不等于业务质量或逐 token 正确性验收。',
        '重复轮复用该 plan 的同一组服务；这是请求级重复，不是独立进程启动的统计置信区间。',
        '','理论模型只生成有限候选和解释窗口；真实计算/HBM 竞争交给实测。即使没有超过原生也如实报告；重复范围重叠不宣称排序显著。',
        '所有原始命令、请求结果、trace、resolved layout、KV 容量和日志位于各配置目录。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    plot_scores(out/'comparison.svg',selected,title='Matched decode-forward rate (token/s)')
    plot_scores(out/'raw_comparison.svg',scores)
    return data


def plot_scores(path,scores,title='Observed decode-forward rate (token/s)'):
    names=sorted(scores,key=lambda n:scores[n]['mean'],reverse=True); width=1000; height=110+48*len(names)
    xmax=max([s['maximum'] for s in scores.values()]+[1])*1.08
    elems=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="25" y="32" font-family="sans-serif" font-size="20">{html.escape(title)}</text>']
    for i,name in enumerate(names):
        s=scores[name]; y=70+48*i; color='#777777' if name=='baseline' else ('#197f80' if s['valid'] else '#b76540')
        elems += [f'<text x="20" y="{y+17}" font-family="sans-serif" font-size="14">{html.escape(name)}</text>',
            f'<rect x="245" y="{y}" width="{610*s["mean"]/xmax:.1f}" height="25" fill="{color}"/>',
            f'<path d="M{245+610*s["minimum"]/xmax:.1f},{y+12} H{245+610*s["maximum"]/xmax:.1f}" stroke="#111" stroke-width="3"/>',
            f'<text x="{255+610*s["maximum"]/xmax:.1f}" y="{y+17}" font-family="sans-serif" font-size="13">{s["mean"]:.1f}</text>']
    elems.append(f'<text x="20" y="{height-14}" font-family="sans-serif" font-size="12">Line: repetition min/max (not a confidence interval). Orange: invalid. Excludes prefill and scheduler gaps.</text></svg>')
    Path(path).write_text('\n'.join(elems)+'\n')
