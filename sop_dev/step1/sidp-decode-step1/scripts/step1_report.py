#!/usr/bin/env python3
"""Aggregate Step1 traces, draw measured curves and make a conservative gate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*q))] if values else None


def load_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize(directory, bucket_tokens=2048):
    records = [r for path in sorted(directory.glob('trace.*.jsonl')) for r in load_lines(path)]
    static = [r for r in records if r['kind'] == 'static_replay']
    groups = defaultdict(list)
    for r in static:
        if not (r['logits_allclose'] and r['argmax_equal']):
            raise ValueError('Invalid static replay: logit equivalence failed')
        mean = statistics.mean(r['seq_lens'])
        groups[(r['batch_size'], r['executed_batch'], r['cuda_graph'], int(mean//bucket_tokens))].append(r)
    points = []
    for (b, executed, graph, bucket), rows in sorted(groups.items()):
        by_trial = defaultdict(list)
        for row in rows:
            by_trial[row['trial']].append(row)
        qs = [1000*sum(x['forward_equivalent_tokens'] for x in items)/sum(x['elapsed_ms'] for x in items)
              for items in by_trial.values()]
        lenses = [x for r in rows for x in r['seq_lens']]
        total_tokens = sum(r['forward_equivalent_tokens'] for r in rows)
        total_ms = sum(r['elapsed_ms'] for r in rows)
        points.append({'batch_size': b, 'executed_batch': executed, 'cuda_graph': graph,
                       'context_bucket_start': bucket*bucket_tokens,
                       'context_bucket_end': (bucket+1)*bucket_tokens,
                       'context_min': min(lenses), 'context_p50': quantile(lenses,.5),
                       'context_p90': quantile(lenses,.9), 'context_max': max(lenses),
                       'windows': len(rows), 'independent_trials': len(by_trial),
                       'trial_ids': sorted(by_trial),
                       'forward_ms': total_ms/sum(r['replays'] for r in rows),
                       'tokens_per_second': 1000*total_tokens/total_ms,
                       'q_trial_min': min(qs), 'q_trial_max': max(qs),
                       'q_trial_cv': statistics.stdev(qs)/statistics.mean(qs) if len(qs)>1 else None,
                       'q_window_min': min(1000*r['forward_equivalent_tokens']/r['elapsed_ms'] for r in rows),
                       'q_window_max': max(1000*r['forward_equivalent_tokens']/r['elapsed_ms'] for r in rows)})
    capacity=[]
    for path in sorted(directory.glob('*.trial.json')):
        meta=json.loads(path.read_text())
        if meta['phase'] != 'capacity':
            continue
        rows=[r for r in records if r.get('trial') == meta['trial'] and r['kind']=='decode']
        if not rows:
            continue
        # Fill/drain are retained. These quantiles describe all recorded decode
        # steps, not an automatically identified steady-state interval.
        bs=[r['batch_size'] for r in rows]
        qs=[r['waiting'] for r in rows]
        usage=[r['pool']['full_token_usage'] for r in rows]
        available=[r['pool']['full_available_size']+r['pool']['full_evictable_size'] for r in rows]
        contexts=[n for r in rows for n in r['seq_lens']]
        capacity.append({'trial': meta['trial'], 'concurrency': meta['concurrency'],
                         'requests': meta['limit'], 'returncode': meta.get('returncode'),
                         'decode_steps':len(rows), 'batch_p50': quantile(bs,.5),
                         'batch_p95': quantile(bs,.95), 'batch_max':max(bs),
                         'waiting_max':max(qs), 'waiting_step_fraction':sum(x>0 for x in qs)/len(qs),
                         'active_kv_peak_fraction':max(usage),
                         'min_free_plus_evictable_tokens':min(available),
                         'max_total_tokens':rows[0]['max_total_tokens'],
                         'context_p50':quantile(contexts,.5), 'context_p90':quantile(contexts,.9),
                         'retract_delta':max(r['retracted_total'] for r in rows)-min(r['retracted_total'] for r in rows)})
    return points, capacity


def calibrate(directory, points, bucket_tokens):
    groups=defaultdict(list)
    for path in directory.glob('trace.*.jsonl'):
        for row in load_lines(path):
            if row['kind']!='decode' or row.get('phase')!='capacity' or row['batch_occurrence']<32:
                continue
            bucket=int(statistics.mean(row['seq_lens'])//bucket_tokens)*bucket_tokens
            groups[(row['batch_size'],row['executed_batch'],row['cuda_graph'],bucket)].append(row['forward_ms'])
    result=[]
    for p in points:
        key=(p['batch_size'],p['executed_batch'],p['cuda_graph'],p['context_bucket_start'])
        values=groups.get(key,[])
        if len(values)<32:
            continue
        median=statistics.median(values)
        result.append({'batch_size':p['batch_size'],'executed_batch':p['executed_batch'],
                       'cuda_graph':p['cuda_graph'],
                       'context_bucket_start':p['context_bucket_start'],'dynamic_steps':len(values),
                       'dynamic_forward_ms_p50':median,'dynamic_forward_ms_p95':quantile(values,.95),
                       'static_forward_ms':p['forward_ms'],
                       'relative_difference':p['forward_ms']/median-1})
    return result


def decide(points, evidence, minimum_gain, max_cv):
    gate={'action':'do_not_early_exit', 'observation':'insufficient_evidence',
          'minimum_gain':minimum_gain, 'max_trial_cv':max_cv,
          'predicts_larger_batch_gain':False, 'predicts_sidp_gain':False,
          'reason':'No confirmed capacity boundary and comparable repeated measurements.'}
    if not evidence or not evidence.get('confirmed'):
        return gate
    if not evidence.get('source_trials') or not evidence.get('reason'):
        raise ValueError('Capacity evidence needs source_trials and reason')
    boundary=evidence['largest_stable_batch']
    grouped=defaultdict(list)
    for p in points:
        if p['batch_size'] <= boundary:
            grouped[(p['context_bucket_start'],p['cuda_graph'])].append(p)
    saturated=[]
    for rows in grouped.values():
        rows=sorted(rows,key=lambda p:p['batch_size'])
        if len(rows)<3 or rows[-1]['batch_size']!=boundary:
            continue
        tail=rows[-3:]
        if len(set(p['batch_size'] for p in tail))!=3 or tail[-1]['batch_size']/tail[0]['batch_size']<1.5:
            continue
        if any(p['independent_trials']<3 or p['windows']<9 or p['q_trial_cv']>max_cv for p in tail):
            continue
        if any(max(p[k] for p in tail)/max(1,min(p[k] for p in tail))>1.15 for k in ('context_p50','context_p90')):
            continue
        padding=[p['executed_batch']/p['batch_size'] for p in tail]
        if max(padding)/min(padding)>1.10:
            continue  # a graph bucket jump is not evidence of compute saturation
        upper_gains=[hi['q_trial_max']/lo['q_trial_min']-1 for lo,hi in zip(tail,tail[1:])]
        # Also require the entire tail to be flat: several small increments
        # must not hide meaningful cumulative growth.
        upper_total=tail[-1]['q_trial_max']/tail[0]['q_trial_min']-1
        if max(upper_gains+[upper_total])<minimum_gain:
            saturated.append({'points':tail,'upper_gain_envelopes':upper_gains,'upper_total_gain':upper_total})
    # Evidence explicitly selects which context groups represent the workload;
    # never let a single short-context bucket decide for unmeasured contexts.
    required=set(evidence.get('required_context_bucket_starts',[]))
    covered={s['points'][0]['context_bucket_start'] for s in saturated}
    if required and required.issubset(covered):
        gate.update(action='early_exit',observation='observed_plateau',
                    reason='Measured tail is flat over the required context groups and confirmed capacity range.',
                    evidence=saturated)
    else:
        gate['reason']='No reproducible plateau covering the required context groups near the confirmed boundary.'
    return gate


def draw(points, capacity, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes=plt.subplots(1,3,figsize=(17,4.8))
    grouped=defaultdict(list)
    annotated=set()
    for p in points:
        grouped[(p['context_bucket_start'],p['context_bucket_end'],p['cuda_graph'])].append(p)
    for (lo,hi,graph), rows in sorted(grouped.items()):
        rows=sorted(rows,key=lambda x:x['batch_size'])
        x=[r['batch_size'] for r in rows]
        label=f'mean context [{lo},{hi}), '+('graph' if graph else 'eager')
        # Mark sparse observations without drawing through missing batches.
        connected=len(rows)>1 and all(b-a==1 for a,b in zip(x,x[1:]))
        style='o-' if connected else 'o'
        axes[0].plot(x,[r['forward_ms'] for r in rows],style,label=label)
        y=[r['tokens_per_second'] for r in rows]
        err=[[r['tokens_per_second']-r['q_window_min'] for r in rows],
             [r['q_window_max']-r['tokens_per_second'] for r in rows]]
        axes[1].errorbar(x,y,yerr=err,fmt=style,capsize=3,label=label)
        for r in rows:
            key=(r['batch_size'],r['executed_batch'])
            if key not in annotated:
                axes[0].annotate(f"exec={r['executed_batch']}",(r['batch_size'],r['forward_ms']),
                                 xytext=(-8,8),textcoords='offset points',fontsize=7)
                annotated.add(key)
    if capacity:
        observed=max(r['batch_max'] for r in capacity)
        for ax in axes[:2]:
            ax.axvline(observed,color='gray',linestyle=':',alpha=.6,label=f'max observed B={observed}')
        axes[2].scatter([r['concurrency'] for r in capacity],[r['batch_p95'] for r in capacity],label='observed B p95')
        axes[2].scatter([r['concurrency'] for r in capacity],[r['batch_max'] for r in capacity],marker='x',label='observed B max')
        secondary=axes[2].twinx()
        secondary.scatter([r['concurrency'] for r in capacity],[100*r['active_kv_peak_fraction'] for r in capacity],color='gray',marker='s',label='active KV peak')
        secondary.set_ylabel('Active KV peak (%)',color='gray')
        secondary.set_ylim(0,100)
        axes[2].set_ylim(0,observed*1.15)
        pressures=sorted({r['concurrency'] for r in capacity})
        axes[2].set_xscale('log',base=2)
        axes[2].set_xticks(pressures,[str(x) for x in pressures])
    for ax,title,ylabel in zip(axes,['Fixed-state full decode','Fixed-state decode throughput','Real workload capacity'],
                              ['Forward time (ms)','Forward-equivalent token/s','Actual decode batch']):
        ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(alpha=.2)
        if ax.lines or ax.collections: ax.legend(fontsize=7)
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=.08,y=.15)
    if capacity:
        handles,labels=axes[2].get_legend_handles_labels()
        h,l=secondary.get_legend_handles_labels()
        axes[2].legend(handles+h,labels+l,fontsize=7,loc='lower right')
    axes[0].set_xlabel('Actual batch');axes[1].set_xlabel('Actual batch');axes[2].set_xlabel('Client concurrency')
    fig.suptitle('Measured native range only; no extrapolation. Bars: window min/max, not confidence intervals.',fontsize=10)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/f'curves.{ext}',dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--context-bucket',type=int,default=2048)
    p.add_argument('--capacity-evidence',type=Path)
    p.add_argument('--minimum-gain',type=float,default=.05)
    p.add_argument('--max-cv',type=float,default=.03)
    args=p.parse_args()
    if args.context_bucket<1 or not 0<args.minimum_gain<1 or not 0<args.max_cv<1:
        p.error('Invalid context bucket or decision threshold')
    out=args.output or args.directory/'report';out.mkdir(parents=True,exist_ok=True)
    points,capacity=summarize(args.directory,args.context_bucket)
    calibration=calibrate(args.directory,points,args.context_bucket)
    evidence=json.loads(args.capacity_evidence.read_text()) if args.capacity_evidence else None
    if evidence and evidence.get('confirmed'):
        trials={row['trial']:row for row in capacity}
        selected=evidence.get('source_trials',[])
        if not selected or any(name not in trials or trials[name]['returncode']!=0 for name in selected):
            raise ValueError('Capacity evidence must reference successful recorded capacity trials')
        if evidence['largest_stable_batch']>max(trials[name]['batch_max'] for name in selected):
            raise ValueError('Claimed capacity exceeds observed batch sizes')
    gate=decide(points,evidence,args.minimum_gain,args.max_cv)
    if gate['action']=='early_exit':
        matched={(p['batch_size'],p['executed_batch'],p['cuda_graph'],p['context_bucket_start']) for p in calibration}
        required={(p['batch_size'],p['executed_batch'],p['cuda_graph'],p['context_bucket_start'])
                  for e in gate['evidence'] for p in e['points']}
        if not required.issubset(matched):
            gate.update(action='do_not_early_exit',observation='insufficient_evidence',
                        reason='Missing matched dynamic/static forward timing checks for the plateau points.')
    if any(abs(row['relative_difference'])>.10 for row in calibration):
        gate.update(action='do_not_early_exit',observation='timing_scope_needs_review',
                    reason='Static/dynamic forward times differ by more than 10% in a matched mean-context bucket; inspect the full distributions.')
    for name,value in [('curve',points),('capacity',capacity),('calibration',calibration),('gate',gate)]:
        (out/f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        if isinstance(value,list) and value:
            with (out/f'{name}.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(value[0]));writer.writeheader();writer.writerows(value)
    draw(points,capacity,out)
    lines=['# Step 1 实测报告','',
           '静态指标：真实多模态 decode 状态上重复完整 ModelRunner.forward；不推进输出、不计采样。',
           'CUDA Event 测得 forward stream 的窗口耗时（含提交间隙），不是纯 kernel busy time。',
           '不同上下文桶与 Graph/eager 路径分别绘图；上下文桶仅用于分组，仍需核对完整长度分布。',
           '',f"结论：`{gate['action']}` / `{gate['observation']}`。{gate['reason']}",
           '该结论不预测更大 batch 或 SIDP 的收益。','',
           '![实测曲线](curves.png)','',
           '| B | 执行 B | 上下文均值桶 | 窗口/独立 trial | ms/forward | 等效 token/s |',
           '|---:|---:|---|---:|---:|---:|']
    for row in points:
        lines.append(f"| {row['batch_size']} | {row['executed_batch']} | {row['context_bucket_start']}–{row['context_bucket_end']} | {row['windows']}/{row['independent_trials']} | {row['forward_ms']:.3f} | {row['tokens_per_second']:.2f} |")
    lines += ['', '容量数据包含填充与排空；p95/最大值不是稳定容量证明。',
              '确认边界需结合 trace 中的等待队列、不可回收活跃 KV、下一个真实请求所需 token、retract 和请求池上限。',
              '动态试验的客户端 summary 只表示端到端服务性能；静态采样阶段的客户端耗时被重放扰动，不用于服务吞吐。']
    lines += ['', '动态/静态计时对照见 `calibration.json`：同 B、执行 B、Graph 路径和上下文均值桶；仍需核对完整长度分布。',
              '不将 HTTP TPOT 作为该对照的 forward 时间。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'points':len(points),'capacity_trials':len(capacity),'gate':gate['action'],'output':str(out)}))


if __name__=='__main__':
    main()
