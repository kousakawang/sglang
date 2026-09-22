#!/usr/bin/env python3
"""Produce a human-readable evidence comparison from the measured run, without reranking by hand."""
import argparse
import html
import math
import statistics
from pathlib import Path
from distribution_core import read,write,sha

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
a=p.parse_args();run=a.run_dir;ranking=read(run/'products/ranking.json');scores=ranking['scores']
if not ranking['complete']: raise RuntimeError('Finish all configured trials first')
c=read(run/'task_config.resolved.json'); selected=ranking['selection_scores']; base=selected['baseline']['mean']
lines=['# 本轮分布差异与后续验证输入','',
    '模型：Qwen2.5-VL-32B-Instruct BF16；8×独立 TP1/DP1/PP1，router，compute + DMA + Event + coord_none，原生 CUDA Graph。',
    f'每配置 {c["measurement"]["repetitions"]} 轮，每轮 {c["measurement"]["requests"]} 条相同真实多模态请求，concurrency={c["measurement"]["concurrency"]}。',
    '','## 交付给下一阶段的三个 plan','',
    '| 排名 | 完整 plan | 匹配后 decode forward token/s | 相对匹配后原生 | 匹配后重复范围 |',
    '|---:|---|---:|---:|---:|']
for i,name in enumerate(ranking['top3'],1):
    s=selected[name]
    lines.append(f'| {i} | [{name}](top3/{i}_{name}.json) | {s["mean"]:.2f} | {s["mean"]/base-1:+.2%} | {s["minimum"]:.2f}–{s["maximum"]:.2f} |')
lines+=['',f'匹配后的本轮原生参考为 {base:.2f} token/s；原始均值为 {scores["baseline"]["mean"]:.2f}。以上均为 decode forward 指标，不能直接当作最终业务吞吐收益。',
    '排序使用同数量公共输入混合，原始分数完整保留；有限候选中的最好实测值不等于全局最优。','',
    (f'前两名均值相差 {selected[ranking["top3"][0]]["mean"]/selected[ranking["top3"][1]]["mean"]-1:.2%}，'
     '名次仍需最终业务复核，不将很小的差距表述为明确优胜。') if len(ranking['top3'])>=2 else '有效候选不足，需要补充证据。','',
    '## 相同层数是否能看出分布差异','']
comparisons={}
for n in c['search']['fetch_counts']:
    names=sorted([x for x in scores if x.startswith(f'n{n:02d}_') and scores[x]['valid']],key=lambda x:scores[x]['mean'],reverse=True)
    lines.append(f'### 每卡 {n} 层\n')
    if len(names)<2:
        lines.append('有效配置不足两个，不能判断分布差异。\n');continue
    best,worst=names[0],names[-1];gap=scores[best]['mean']/scores[worst]['mean']-1
    separation=scores[best]['minimum']>scores[worst]['maximum']
    comparisons[str(n)]=dict(best=best,worst=worst,relative_gap=gap,repetition_ranges_separated=separation)
    lines.append(f'真实 batch 混合下，{best} 相对 {worst} 的 decode 指标差 {gap:.2%}；两者重复范围{"未重叠" if separation else "有重叠"}。这仍可能包含 batch/context/调度差异。\n')
    m=ranking['matched'][str(n)]
    if not m.get('results'):
        lines.append(f'公共 B/Graph/context 支持不足：{m["reason"]}，不进一步归因。\n');continue
    lines.append(f'公共实际 B / Graph B / 上下文桶的最低样本覆盖 {m["minimum_coverage"]:.1%}，匹配诊断有效：{m["valid"]}。\n')
    lines+=['| 分布 | 匹配后的 token/s 均值 | 重复范围 | 匹配后的 forward ms |','|---|---:|---:|---:|']
    means={}
    for name,rows in sorted(m['results'].items()):
        q=[r['normalized_group_token_s'] for r in rows];times=[r['weighted_forward_ms'] for r in rows]
        means[name]=statistics.mean(q)
        lines.append(f'| {name} | {statistics.mean(q):.2f} | {min(q):.2f}–{max(q):.2f} | {statistics.mean(times):.3f} |')
    fastest=max(means,key=means.get);slowest=min(means,key=means.get)
    comparisons[str(n)].update(matched_valid=m['valid'],matched_best=fastest,matched_worst=slowest,
                                matched_relative_gap=means[fastest]/means[slowest]-1)
    lines+=['',f'匹配诊断中 {fastest} 相对 {slowest} 差 {means[fastest]/means[slowest]-1:.2%}。',
        '只有匹配覆盖足够时才把它作为布局影响的补充证据；合并 GPU 与粗上下文桶仍不是完全固定状态实验。','']
lines+=['![同层数公共输入桶下的 decode 耗时](matched_latency.svg)','',
    '图中横轴按各层数的实测范围放大；线段为两轮 min/max，不是置信区间。','',
    '## 容量、运行与请求指标','',
    '| 配置 | KV tokens/卡（min–max） | 两轮实际 B 的样本范围 | 平均请求墙钟秒 | 请求输出 token/s 均值 | KV 回退 |',
    '|---|---:|---:|---:|---:|---:|']
all_requests=0; all_cached=0
invalid=[]
for name in ['baseline',*sorted(n for n in scores if n!='baseline')]:
    r=read(run/name/'result.json');trials=r['trials']
    caps=[m['final_kv_tokens'] for t in trials for m in t['decode']['members']]
    batches=[int(b) for t in trials for m in t['decode']['members'] for b in m['batch_histogram']]
    all_requests+=sum(t['request_count'] for t in trials)
    all_cached+=sum(x['nonzero_cached_batches'] for t in trials for x in t['prefix_cache_evidence'])
    for t in trials:
        for m in t['decode']['members']:
            if not m['valid']: invalid.append(f'{name}/{t["trial"]}/rank{m["rank"]}: {", ".join(m["reasons"])} (retractions={m["retractions"]})')
    lines.append(f'| {name} | {min(caps)}–{max(caps)} | {min(batches)}–{max(batches)} | {statistics.mean(t["wall_s"] for t in trials):.2f} | {statistics.mean(t["end_to_end_output_token_s"] for t in trials):.2f} | {scores[name]["retractions"]} |')
lines+=['',f'总计 {all_requests} 次请求执行；记录到 {all_cached} 个有 prefix 命中的 prefill batch（chunked prefill 计数，不是请求命中率）。',
    '未通过有效性检查的测量：' + ('；'.join(invalid) if invalid else '无') + '。',
    '墙钟指标包含 prefill、图像处理、排队和尾部 drain，仅作本轮运行诊断；最终业务测试仍须用其正式请求集合与评测口径。',
    '','## 结论边界','',
    '- 各 plan 的逻辑每轮源总 payload 相等；实际每秒流量会随独立服务 forward 速率变化。固定单源消除多接收方出口争抢，并不保证总是最快。',
    '- 本轮同配置重复两次请求，服务仅启动一次；重复范围是观测波动，不是统计置信区间。',
    '- 基线在开头测量，SIDP 顺序固定种子打散；没有通过跨服务 barrier 强制阶段对齐，也没有完全控制温度/频率/实际 prefill 重叠。',
    '- 有 KV 回退的 plan 保留全部测量但不进入前三；这是服务有效性筛选，不能据此断言该分布在更保守调度下永远无效。',
    '- 没有超过原生、或不同分布差异落在噪声范围内，都属于允许的结论。下一阶段验证前三配置的实际业务收益。',
    '', '[完整报告与图](report.md) · [结构化排名及公共桶](ranking.json)']
(run/'products/analysis.md').write_text('\n'.join(lines)+'\n')
write(run/'products/comparisons.json',dict(comparisons=comparisons,total_request_executions=all_requests,
    source_sha256=sha(__file__),ranking_sha256=sha(run/'products/ranking.json')))
elements=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="25" y="32" font-family="sans-serif" font-size="20">Same-count matched decode forward latency (ms)</text>']
for panel,n in enumerate(c['search']['fetch_counts']):
    group=ranking['matched'][str(n)]; rows=group.get('results',{}); top=65+panel*270
    elements.append(f'<text x="25" y="{top}" font-family="sans-serif" font-size="16">{n} fetch layers / rank; common coverage {group.get("minimum_coverage",0):.1%}; valid={group["valid"]}</text>')
    if not rows: continue
    values=[r['weighted_forward_ms'] for rr in rows.values() for r in rr]
    lo=math.floor(min(values)*10)/10-.1; hi=math.ceil(max(values)*10)/10+.1
    x=lambda ms:230+650*(ms-lo)/(hi-lo)
    for j in range(5):
        v=lo+(hi-lo)*j/4; xx=x(v)
        elements += [f'<path d="M{xx:.2f},{top+14} V{top+194}" stroke="#dddddd"/>',
            f'<text x="{xx-18:.2f}" y="{top+217}" font-family="sans-serif" font-size="12">{v:.2f}</text>']
    for i,(name,rr) in enumerate(sorted(rows.items())):
        vals=[r['weighted_forward_ms'] for r in rr]; avg=statistics.mean(vals); yy=top+38+42*i
        color='#197f80' if 'single' in name else '#a36626'
        elements += [f'<text x="25" y="{yy+5}" font-family="sans-serif" font-size="14">{html.escape(name)}</text>',
            f'<path d="M{x(min(vals)):.2f},{yy} H{x(max(vals)):.2f}" stroke="{color}" stroke-width="3"/>',
            f'<circle cx="{x(avg):.2f}" cy="{yy}" r="5" fill="{color}"/>',
            f'<text x="900" y="{yy+5}" font-family="sans-serif" font-size="13">{avg:.3f}</text>']
elements += ['<text x="25" y="626" font-family="sans-serif" font-size="12">Zoomed independent axes. Point: repeat mean. Line: min/max, not confidence interval. Lower is faster.</text></svg>']
(run/'products/matched_latency.svg').write_text('\n'.join(elements)+'\n')
print(run/'products/analysis.md')
