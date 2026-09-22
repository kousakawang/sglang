#!/usr/bin/env python3
"""Offline verification/report for this isolated, predeclared ABBA experiment."""
import argparse
import collections
import copy
import hashlib
import itertools
import json
from pathlib import Path
import statistics as st
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / 'sidp/SIDP_SOP/sop_dev/distribution_opt/scripts'))
sys.path.insert(0, str(REPO / 'sidp/SIDP_SOP/sop_dev/test_and_summary/scripts'))
from distribution_core import matched_comparison
from business_core import layout
from render_report import layout_svg


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n')


def geometry(root):
    names = ['n06_multi_uniform', 'n06_multi_gap_repaired']
    plans = {n: read(root / 'inputs' / (n + '.json')) for n in names}
    a, b = [plans[n]['fetch_layers'] for n in names]
    layouts = {n: layout(p) for n, p in plans.items()}
    assert layouts[names[0]]['receiver_to_source_layer_counts'] == layouts[names[1]]['receiver_to_source_layer_counts']
    changes = []
    for r in range(8):
        old, new = a[str(r)], b[str(r)]
        # Reproduce the original predeclared repair, preserving sources/endpoints.
        legal = []
        for middle in itertools.product(*[range(l % 8, 64, 8) for l in old[1:-1]]):
            row = [old[0], *middle, old[-1]]
            gaps = [y - x for x, y in zip(row, row[1:])]
            if min(gaps) < 9:
                continue
            score = (sum(x != y for x, y in zip(old, row)),
                     sum(abs(x - y) for x, y in zip(old, row)), sum(g*g for g in gaps), row)
            legal.append((score, row))
        assert min(legal)[1] == new
        assert [x % 8 for x in old] == [x % 8 for x in new]
        changes.append(dict(rank=r, before=old, after=new,
            gaps_before=[y-x for x, y in zip(old, old[1:])],
            gaps_after=[y-x for x, y in zip(new, new[1:])],
            two_step_gaps_before=[old[j]-old[j-2] for j in range(2, 6)],
            two_step_gaps_after=[new[j]-new[j-2] for j in range(2, 6)]))
    for n, p in layouts.items():
        dest = root / 'products' / 'figures' / (n + '.svg')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(layout_svg(n, p))
    write(root / 'products' / 'geometry.json', dict(ranks=changes, layouts=layouts))
    return names, changes


def analyze(root):
    names, changes = geometry(root)
    c = read(root / 'inputs/config.json')
    state = read(root / 'execution.json')
    assert state['phase'] == 'complete' and len(state['blocks']) == 4
    variants = {n: dict(completed=True, trials=[]) for n in names}
    trials = []
    evidence = {}
    for block in state['blocks']:
        path = root / block['result_path']
        directory = path.parent
        result = read(path)
        assert result['completed'] and block['valid']
        t = copy.deepcopy(result['trials'][0])
        t['trial'] = block['block']
        assert t['returncode'] == 0 and t['all_requests_succeeded'] and t['decode']['valid']
        raw = [json.loads(l) for l in (directory / 'r1.results.jsonl').read_text().splitlines()]
        assert len(raw) == c['measurement']['requests']
        assert {r['index'] for r in raw} == set(range(c['workload']['offset'], c['workload']['offset'] + len(raw)))
        assert all(r['ok'] and r['response']['choices'] for r in raw)
        summary = read(directory / 'r1.results.summary.json')
        assert summary['successes'] == len(raw) and summary['failures'] == 0
        assert sum(r['response']['usage']['completion_tokens'] for r in raw) == summary['usage']['output_tokens'] == t['output_tokens']
        for filename, expected in t['raw_sha256'].items():
            assert sha(directory / filename) == expected
        expected_plan = read(root / 'inputs' / (block['variant'] + '.json'))
        for rank in read(directory / 'resolved_layouts.json'):
            assert sorted(l for part in rank['layouts'] for l in part['fetch_layers']) == expected_plan['fetch_layers'][str(rank['rank'])]
        cleanup = read(directory / 'cleanup.json')
        assert not any(g['processes'] for g in cleanup['gpus'])
        variants[block['variant']]['trials'].append(t)
        members = t['decode']['members']
        for member in members:
            assert member['graph_batches'] and member['retractions'] == 0
        trials.append(dict(block=block['block'], variant=block['variant'],
            elapsed_s=summary['elapsed_s'], output_tokens=t['output_tokens'],
            output_token_s=t['output_tokens']/summary['elapsed_s'], input_tokens=summary['usage']['input_tokens'],
            outer_client_wall_s=t['wall_s'], raw_decode_token_s=t['decode']['group_decode_forward_tokens_per_second'],
            members=members, prefix_cache_evidence=t['prefix_cache_evidence'], result=block['result_path']))
        for p in sorted(directory.rglob('*')):
            if p.is_file():
                evidence[str(p.relative_to(root))] = sha(p)
    matched = matched_comparison(variants, c['measurement'])
    stats = {}
    for n in names:
        tt = [t for t in trials if t['variant'] == n]
        mm = matched.get('results', {}).get(n, [])
        stats[n] = dict(mean_matched_forward_ms=st.mean(t['weighted_forward_ms'] for t in mm) if mm else None,
            mean_matched_decode_token_s=st.mean(t['normalized_group_token_s'] for t in mm) if mm else None,
            matched_decode_range=[min(t['normalized_group_token_s'] for t in mm), max(t['normalized_group_token_s'] for t in mm)] if mm else None,
            mean_client_elapsed_s=st.mean(t['elapsed_s'] for t in tt),
            pooled_client_output_token_s=sum(t['output_tokens'] for t in tt)/sum(t['elapsed_s'] for t in tt),
            per_trial_client_output_token_s=[t['output_token_s'] for t in tt],
            mean_raw_decode_token_s=st.mean(t['raw_decode_token_s'] for t in tt))
    rank_matched = {}
    # Diagnostic only: matching separately within each physical rank, preserving
    # identical strata across all four trials; no cherry-picking of ranks/cells.
    for rank in range(8):
        vv = copy.deepcopy(variants)
        for v in vv.values():
            for t in v['trials']:
                t['decode']['members'] = [m for m in t['decode']['members'] if m['rank'] == rank]
        r = matched_comparison(vv, c['measurement'])
        # Existing helper scales by eight: explicitly undo that for a single GPU.
        for rows in r.get('results', {}).values():
            for row in rows:
                row['rank_token_s'] = row.pop('normalized_group_token_s') / 8
        r['device_pooling'] = False
        r['scope'] = 'Exploratory physical-rank matching, same strata across all four trials; context buckets remain approximate'
        rank_matched[str(rank)] = r
    protected = read(root / 'inputs/protected_sources.json')
    changed = [p for p, expected in protected.items() if not (REPO / p).is_file() or sha(REPO / p) != expected]
    assert not changed, changed
    final_gpus = read(root / 'final_gpu_state.json')
    assert not any(g['processes'] for g in final_gpus)
    a, b = [stats[n] for n in names]
    gain = (b['mean_matched_decode_token_s']/a['mean_matched_decode_token_s'] - 1)*100 if matched['valid'] else None
    bizgain = (b['pooled_client_output_token_s']/a['pooled_client_output_token_s'] - 1)*100
    overlaps = (matched['valid'] and b['matched_decode_range'][0] <= a['mean_matched_decode_token_s'] <= b['matched_decode_range'][1])
    assessment = ('原版均值位于调整版两轮的范围内，调整版两轮一高一低；本轮没有显示稳定的 decode 提升。'
                  if overlaps else '保留均值和逐轮结果；两次重复不足以保证长期排名。')
    out = dict(config=c, variants=stats, matched=matched, per_rank_matched=rank_matched, trials=trials,
        decode_gain_percent=gain, client_gain_percent=bizgain, assessment=assessment,
        verification=dict(protected_sources_unchanged=len(protected), all_requests_successful=sum(c['measurement']['requests'] for _ in trials),
            all_gpus_released=True, raw_responses_checked=True, resolved_plans_checked=True),
        geometry=changes, scope='Isolated placement ABBA with decode Event hook; not a fresh native baseline or final no-hook business benchmark')
    write(root / 'products' / 'summary.json', out)
    write(root / 'products' / 'evidence_sha256.json', evidence)
    lines = ['# n06_multi_uniform 层间距修复：独立 A/B 实测', '',
        f'匹配实际 B / Graph B / context 后的 decode 吞吐变化：**{gain:+.2f}%**。' if gain is not None else '共同样本覆盖不足，不输出有效的匹配后 decode 收益结论。',
        f'客户端请求阶段的合并输出吞吐变化：**{bizgain:+.2f}%**。', '',
        assessment, '',
        '业务指标也没有给出提升证据。原始 EOS 下输出 token 数、排队和收尾过程有波动；不能用本轮两次业务结果断言确定退化。', '',
        '本轮仅在独立实验目录新增 plan、运行脚本和结果；没有修改原 SOP、历史 golden 或框架。', '',
        '## 实验设置', '',
        '- A = 原始 n06_multi_uniform；B = n06_multi_gap_repaired。顺序 A–B–B–A，每轮重新启动全部 8 个独立服务。',
        '- 8×H20，Qwen2.5-VL-32B BF16，TP1/DP1/PP1，round-robin router；compute / DMA / Event / coord_none，原生 CUDA Graph。',
        '- 每轮同一批 96 条真实多模态请求，concurrency=80，原始 EOS；清空 radix cache 后自然命中共享 prefix。',
        '- 复用 distribution_opt 的 decode Event 采样：每 4 步采样，丢弃前 64 步，仅保留 waiting>0 的 decode。',
        '- 主指标按实际 batch、Graph batch、平均 context 的 1024-token 桶匹配，四轮使用相同权重；它是 forward 吞吐，不包含 prefill/调度/排队/收尾。',
        '- 次指标为客户端 summary 的 elapsed_s 和 Σoutput_tokens/Σelapsed_s，包含完整请求阶段，排除启动、capture 与客户端媒体预处理；本轮有相同的采样 hook。',
        '- 这是两种分布的比较，原版作为对照；没有新增原生无 SIDP baseline。', '',
        '## 主结果', '',
        '| 配置 | 匹配后 forward ms | 匹配后 decode token/s | 两轮 decode 范围 | 平均请求阶段秒 | 合并输出 token/s |',
        '| --- | ---: | ---: | --- | ---: | ---: |']
    for n, s in stats.items():
        lo, hi = s['matched_decode_range']
        lines.append(f'| {n} | {s["mean_matched_forward_ms"]:.4f} | {s["mean_matched_decode_token_s"]:.2f} | {lo:.2f}–{hi:.2f} | {s["mean_client_elapsed_s"]:.3f} | {s["pooled_client_output_token_s"]:.2f} |')
    lines += ['', f'共同样本覆盖最低 {matched.get("minimum_coverage", 0):.2%}；有效性：{matched["valid"]}。',
        '以上范围是两轮观测 min/max，不是置信区间。按 GPU 合并匹配；有限宽度的 context 桶不能消除请求组成和运行时争用差异。', '',
        '## 每轮与容量', '',
        '| 轮次 | 匹配 decode token/s | forward ms | 请求秒 | 输出 tokens | 输出 token/s | KV tokens/卡 | queued 实际 B |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for t in trials:
        m = next(x for x in matched['results'][t['variant']] if x['trial'] == t['block'])
        kv = sorted({x['final_kv_tokens'] for x in t['members']})
        bs = sorted({int(b) for x in t['members'] for b in x['batch_histogram']})
        lines.append(f'| [{t["block"]}](../{t["result"]}) | {m["normalized_group_token_s"]:.2f} | {m["weighted_forward_ms"]:.4f} | {t["elapsed_s"]:.3f} | {t["output_tokens"]} | {t["output_token_s"]:.2f} | {kv} | {bs} |')
    lines += ['', '## 层位置变化', '',
        '只调整 rank 2、3、5、6 的 6 个位置，其他 rank 不变。每卡 6 层、首尾位置、每个 fetch 序号的 owner 与 recv_buffer 均保持一致；源流量矩阵不变，每个源每逻辑轮供给 6 层。',
        '每卡每次稳态 forward 接收 6×810 MiB = 4.7461 GiB；双 buffer 下结构净释放 (6−2)×810 MiB = 3.1641 GiB。', '',
        '| rank | 原始 fetch | 调整后 fetch | 相邻层号间距（前→后） |',
        '| ---: | --- | --- | --- |']
    for r in changes:
        lines.append(f'| {r["rank"]} | {r["before"]} | {r["after"]} | {r["gaps_before"]} → {r["gaps_after"]} |')
    lines += ['', '相邻 fetch 的最小层号差由 1 增至 9；同 buffer 的两步层号差最小值由 10 增至 18。这是静态位置指标，不等同于实测 overlap 时长。首尾 fetch 位置不变，但 rank2 倒数第二个 fetch 从 47 移到 39，下一 forward 首层的尾部预取触发位置也提前；不能声称所有尾部窗口完全不变。', '',
        'C=本地常驻 FFN，数字=源 rank；红色 recv_buffer_1 / 蓝色 recv_buffer_2，所有位置仍执行计算。', '',
        '![原版](figures/n06_multi_uniform.svg)', '', '![调整版](figures/n06_multi_gap_repaired.svg)', '',
        '## 逐卡诊断', '',
        '各物理 GPU 单独匹配四轮的公共 B/Graph/context；仅诊断，不替代上面的全组主指标。', '',
        '| rank | 修改位置 | A forward ms | B forward ms | rank 吞吐变化 | 最低覆盖 | 有效 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | --- |']
    for r, m in rank_matched.items():
        if not m.get('results'):
            lines.append(f'| {r} | {int(r) in [2,3,5,6]} | — | — | — | — | false |')
            continue
        aa, bb = [m['results'][n] for n in names]
        delta = 100*(st.mean(x['rank_token_s'] for x in bb)/st.mean(x['rank_token_s'] for x in aa)-1)
        lines.append(f'| {r} | {int(r) in [2,3,5,6]} | {st.mean(x["weighted_forward_ms"] for x in aa):.4f} | {st.mean(x["weighted_forward_ms"] for x in bb):.4f} | {delta:+.2f}% | {m["minimum_coverage"]:.2%} | {m["valid"]} |')
    lines += ['', '逐物理 rank 匹配中，只有 rank2 达到预先设定的 50% 覆盖门槛，其余逐卡差异不可作为可靠收益判断。全组按 GPU 合并后的共同覆盖通过门槛，但不能替代逐层 stall 归因。', '',
        '## 验证与解释边界', '',
        f'- {out["verification"]["all_requests_successful"]} 个请求全部成功；逐行核对原始响应、summary token 数及已记录哈希。runtime_only，不声称逐 token 输出一致。',
        '- 四轮全部 8 卡的 resolved layout 与对应 JSON 一致，raw CUDA IPC 路径通过原测量器检查，decode 样本全部使用 Graph，KV retraction 为 0。',
        '- 每轮服务均按 PID 身份清理，实验结束全部 GPU 无遗留计算进程。',
        f'- {len(protected)} 个原 SOP/关键框架文件哈希与实验前一致。',
        '- 修复保持 owner 序列与逻辑流量不变，但通信触发时刻会变；没有逐层 stall trace，不能把任何差异完全归因为某两个相邻 fetch 阻塞。',
        '- 代码中双 buffer 在 fetch j−2 计算完成后即可搬运 j；相邻的 j−1/j 并不意味着直到 j−1 完成才开始搬运 j。本次结果与原版已有足够 overlap 的解释相容，但没有 trace 证实这个机制。',
        '- 未修改正式搜索策略；是否增加间距检查或修复候选，应结合本次结果继续讨论。', '',
        '建议后续把间距检查作为生成额外修正版候补的依据，保留原版一起实测；本轮证据不支持仅因相邻就直接剔除原版或认定修正版更优。', '',
        '[结构化结果](summary.json) · [布局数据](geometry.json) · [原始证据哈希](evidence_sha256.json) · [预先固定的实验协议](../protocol.md)', '']
    (root / 'products/report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(decode_gain_percent=gain, client_gain_percent=bizgain, variants=stats, verification=out['verification']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    if args.geometry_only:
        geometry(ROOT)
        print('Geometry and predeclared repair verified; figures generated.')
    else:
        analyze(ROOT)
