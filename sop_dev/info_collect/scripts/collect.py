#!/usr/bin/env python3
"""Read-only Qwen2.5-VL BF16/TP1/PP1 information collection and exact replay.

freeze-inputs archives existing experiment evidence; collect rereads checkpoint
headers, input records, source code and hardware. Neither command launches a
model, sends generation requests, nor changes a service. compare uses stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.metadata
import json
import math
import re
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path


RULE_FILES = [
    'sglang/python/sglang/srt/models/qwen2.py',
    'sglang/python/sglang/srt/models/qwen2_5_vl.py',
    'sglang/python/sglang/srt/model_executor/model_runner.py',
    'sglang/python/sglang/srt/layers/sidp/sidp_manager.py',
    'sglang/python/sglang/srt/layers/sidp/weight_codec.py',
    'sglang/python/sglang/srt/mem_cache/kv_cache_configurator.py',
    'sglang/python/sglang/srt/mem_cache/memory_pool.py',
    'sglang/python/sglang/srt/mem_cache/allocation_sizing.py',
    'sglang/python/sglang/srt/model_executor/model_runner_components/kv_pool_runtime.py',
]
VARIANTS = ['baseline', 'plan_a_spread8', 'plan_b_tail8', 'plan_c_spread16']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(encoded(value))


def rule_hashes():
    return {p: digest(Path(p).read_bytes()) for p in RULE_FILES}


def freeze_inputs(args):
    """Freeze observations, not answers produced by this collector."""
    require(not args.out.exists(), 'Use a fresh input snapshot path')
    root, step = args.adaptation_run, args.step1_run
    readiness = read(root / 'evaluation_readiness.json')
    require(readiness['ready'] and not readiness['errors'], 'Adaptation must be ready')
    source_hashes = {}

    def source(path):
        source_hashes[str(path)] = digest(path.read_bytes())
        return read(path)

    evidence = {
        'schema_version': 1,
        'step1': {name: source(step / ('capacity_evidence.json' if name == 'capacity_evidence' else f'report/{name}.json'))
                  for name in ('gate', 'curve', 'capacity', 'capacity_evidence')},
        'adaptation_environment': source(root / 'environment.json'),
        'verification_environment': source(root / 'verification_environment.json'),
        'framework_sha256': rule_hashes(),
        'variants': {},
    }
    for variant in VARIANTS:
        directory = root / variant
        members = source(directory / 'server_info.json')
        require(len(members) == 8, 'This case requires eight member snapshots')
        summaries = []
        for rank, member in enumerate(members):
            log_path = directory / f'worker_{rank}.log'
            raw = log_path.read_bytes()
            source_hashes[str(log_path)] = digest(raw)
            log = raw.decode(errors='replace')
            limits = re.findall(r'max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=(\d+), max_running_requests=(\d+), context_len=(\d+)', log)
            require(bool(limits), f'Missing effective limits: {log_path}')
            dtype = re.findall(r'KV Cache is allocated\. dtype: ([^,]+)', log)
            require(dtype and set(dtype) == {'torch.bfloat16'}, f'Unsupported KV dtype: {dtype}')
            args_line = next(line for line in log.splitlines() if 'server_args=ServerArgs(' in line)
            require('page_size=1,' in args_line and 'quantization=None,' in args_line
                    and 'speculative_algorithm=None,' in args_line, 'Unsupported original service configuration')
            facts = {key: int(value) for key, value in zip(
                ('final_tokens_logged', 'chunked_prefill_size', 'max_prefill_tokens', 'max_running_requests', 'context_len'), limits[-1])}
            facts['kv_dtype'] = 'bfloat16'
            facts['page_size'] = 1
            facts['disable_radix_cache'] = 'disable_radix_cache=True,' in args_line
            facts['speculative_algorithm'] = None
            facts['graph_padding_enabled'] = 'disable_cuda_graph_padding=False,' in args_line
            facts['buffer_slots'] = [int(x) for x in re.findall(r'allocated (\d+) buffer slots', log)]
            facts['physical_release_log_gib_rounded'] = re.findall(r'released non-local weight storage: ([^\n]+)', log)
            # These retained lines have timestamps removed, and are evidence only.
            summaries.append(dict(member_rank=rank, snapshot=member, log_facts=facts))
        result = readiness['variants'][variant]
        evidence['variants'][variant] = {
            'members': summaries,
            'outputs_equal': result.get('outputs_equal', True),
            'observed_decode_batches': result['observed_decode_batches'],
            'cuda_graph_decode': result['cuda_graph_decode'],
            'routed_requests_per_member': result['routed_requests_per_member'],
            'runtime_layouts': result['layouts'],
            'plan': source(root / 'plans' / f'{variant}.json') if variant != 'baseline' else None,
        }
    usage = []
    for path in sorted((root / 'baseline').glob('wave_*.results.jsonl')):
        source_hashes[str(path)] = digest(path.read_bytes())
        for line in path.read_text().splitlines():
            row = json.loads(line)
            require(row['ok'], 'Baseline contains failed requests')
            usage.append(dict(index=row['index'], custom_id=row['custom_id'],
                              response_usage=row['response']['usage']))
    require(sorted(x['index'] for x in usage) == list(range(16)), 'Need exact request coverage 0..15')
    evidence['request_usage'] = sorted(usage, key=lambda x: x['index'])
    evidence['source_file_sha256'] = source_hashes
    write(args.out, evidence)
    print(f'Archived existing observations: {args.out}')


def load_config(path):
    import yaml
    config = yaml.safe_load(path.read_text())
    require(config['schema_version'] == 1, 'Unsupported schema')
    require(config['adapter'] == 'qwen2_5_vl_bf16_tp1_pp1', 'Choose/implement an appropriate model adapter')
    require(config['deployment'] == dict(member_count=8, gpu_ids=list(range(8)), tp=1, dp=1, pp=1),
            'This adapter is validated for 8xTP1/DP1/PP1')
    contexts = config['capacity_scenarios']['resident_tokens_per_request']
    require(contexts and contexts == sorted(set(contexts)) and all(type(x) is int and x > 0 for x in contexts),
            'Context scenarios must be unique increasing positive integers')
    evidence_path = Path(config['inputs']['observations'])
    if not evidence_path.is_absolute():
        evidence_path = path.parent / evidence_path
    return config, evidence_path


def checkpoint_inventory(model_path, config):
    index_path = model_path / 'model.safetensors.index.json'
    index = read(index_path)
    tensor_map, headers = {}, {}
    item_bytes = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'U8': 1}
    for shard in sorted(set(index['weight_map'].values())):
        require(Path(shard).name == shard, 'Unexpected checkpoint shard path')
        path = model_path / shard
        with path.open('rb') as stream:
            header_size = struct.unpack('<Q', stream.read(8))[0]
            require(0 < header_size < 100_000_000, 'Invalid safetensors header')
            raw = stream.read(header_size)
        header = json.loads(raw)
        headers[shard] = digest(raw)
        ranges = []
        for name, spec in header.items():
            if name == '__metadata__':
                continue
            start, end = spec['data_offsets']
            size = end - start
            require(spec['dtype'] in item_bytes and size == math.prod(spec['shape']) * item_bytes[spec['dtype']],
                    f'Unsupported tensor representation: {name}')
            require(0 <= start <= end <= path.stat().st_size - 8 - header_size, 'Invalid tensor range')
            require(name not in tensor_map and index['weight_map'].get(name) == shard, 'Index/header mismatch')
            tensor_map[name] = dict(shape=spec['shape'], dtype=spec['dtype'], bytes=size,
                                    checkpoint_shard=shard, checkpoint_data_offsets=[start, end])
            ranges.append((start, end))
        ranges.sort()
        require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), 'Aliased checkpoint ranges need another adapter')
    require(set(tensor_map) == set(index['weight_map']), 'Incomplete checkpoint headers')
    layers = []
    hidden, intermediate = config['hidden_size'], config['intermediate_size']
    for lid in range(config['num_hidden_layers']):
        prefix = f'model.layers.{lid}.mlp.'
        components = {}
        for name, shape in [('gate_proj.weight', [intermediate, hidden]),
                            ('up_proj.weight', [intermediate, hidden]), ('down_proj.weight', [hidden, intermediate])]:
            entry = tensor_map[prefix + name]
            require(entry['shape'] == shape and entry['dtype'] == 'BF16', f'Unexpected FFN: {prefix + name}')
            components[prefix + name] = entry
        require({n for n in tensor_map if n.startswith(prefix)} == set(components), 'Extra MLP tensors need explicit handling')
        size = sum(x['bytes'] for x in components.values())
        layers.append(dict(layer_id=lid, segment_local_id=lid, owner_rank=lid % 8,
            checkpoint_components=components,
            runtime_tensors=[dict(name='gate_up_proj.weight', shape=[2 * intermediate, hidden], dtype='bfloat16',
                bytes=2 * components[prefix + 'gate_proj.weight']['bytes'], contiguous=True,
                source_tensors=[prefix + 'gate_proj.weight', prefix + 'up_proj.weight']),
                dict(name='down_proj.weight', shape=[hidden, intermediate], dtype='bfloat16',
                bytes=components[prefix + 'down_proj.weight']['bytes'], contiguous=True,
                source_tensors=[prefix + 'down_proj.weight'])],
            logical_weight_bytes=size, reclaimable_parameter_storage_bytes=size, transfer_payload_bytes=size,
            compatibility_group='dense_bf16_5120_27648',
            storage_semantics='distinct layer parameter storage; checkpoint gate/up packed by verified TP1 loader; allocator rounding excluded'))
    categories = collections.Counter()
    for name, tensor in tensor_map.items():
        category = ('decoder_ffn' if re.match(r'model.layers.\d+.mlp\.', name)
                    else 'vision' if name.startswith('visual.') else 'other_model_weights')
        categories[category] += tensor['bytes']
    return dict(status='derived_from_checkpoint_metadata_and_pinned_unquantized_loader', layers=layers,
                checkpoint_tensor_bytes_by_category=dict(categories), checkpoint_total_tensor_bytes=sum(categories.values()),
                checkpoint_tensor_count=len(tensor_map), unique_checkpoint_ranges=True,
                measurement_limit='No in-process tensor introspection; no weight contents loaded or hashed. Shapes/packing are checked against pinned BF16 TP1 code.'), {
                    'index_sha256': digest(index_path.read_bytes()), 'shard_header_sha256': headers}


def hardware():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version',
                                   '--format=csv,noheader,nounits'], text=True)
    devices = []
    for line in raw.splitlines():
        index, name, mib, driver = [x.strip() for x in line.split(',')]
        devices.append(dict(index=int(index), name=name, memory_total_bytes=int(mib) * 1024**2,
                            driver_version=driver))
    topology = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)
    topology = re.sub(r'\x1b\[[0-9;]*m', '', topology)
    rows = [line.split() for line in topology.splitlines() if re.match(r'^GPU\d+\s', line)]
    matrix = {row[0]: row[1:1 + len(devices)] for row in rows}
    require(len(devices) == 8 and len(matrix) == 8, 'This testcase requires eight visible GPUs')
    return dict(status='observed_current_hardware', devices=sorted(devices, key=lambda x: x['index']),
                gpu_link_matrix=matrix, link_labels_are_not_measured_bandwidth=True)


def workload(config, evidence):
    path = Path(config['inputs']['requests_jsonl'])
    offset, count = config['inputs']['sample_offset'], config['inputs']['request_count']
    require(offset == 0 and count == 16, 'Evidence snapshot covers first 16 records')
    with path.open('rb') as stream:
        raw = [stream.readline() for _ in range(count)]
    selected_hash = digest(b''.join(raw))
    require(selected_hash == evidence['verification_environment']['input']['sha256'], 'Input records changed')
    rows = []
    for index, line in enumerate(raw):
        request = json.loads(line)
        body = request['body']
        observed = evidence['request_usage'][index]
        require(request['custom_id'] == observed['custom_id'], 'Request index/id mismatch')
        usage = observed['response_usage']
        require(body.get('temperature') == 0 and body.get('max_completion_tokens') == 2048,
                'Generation parameters changed')
        prompt = usage['prompt_tokens']
        rows.append(dict(index=index, custom_id=request['custom_id'], temperature=body['temperature'],
            requested_max_completion_tokens=body['max_completion_tokens'], preserve_eos=True,
            prompt_tokens=prompt, completion_tokens=usage['completion_tokens'],
            total_tokens=usage['total_tokens'], video_tokens=usage.get('prompt_tokens_details', {}).get('video_tokens'),
            prompt_plus_requested_output_budget=prompt + body['max_completion_tokens']))
    require(all(row['video_tokens'] is not None for row in rows), 'Need actual multimodal token accounting')
    def stats(key):
        values = sorted(r[key] for r in rows)
        return dict(min=values[0], p50=values[math.ceil(.5 * len(values)) - 1],
                    p90=values[math.ceil(.9 * len(values)) - 1], max=values[-1])
    return dict(status='request_parameters_reread_and_prior_runtime_usage_reused', sample_sha256=selected_hash,
                request_count=count, requests=rows,
                summary={key: stats(key) for key in ('prompt_tokens', 'completion_tokens', 'video_tokens',
                                                    'prompt_plus_requested_output_budget')},
                prefix_sharing_and_marginal_kv_admission='unknown; usage totals are logical tokens, not incremental physical KV allocation',
                scope='fixed first 16 original video requests; no new inference performed')


def plans_and_capacity(evidence, weights, model, scenario_contexts):
    require(set(evidence['variants']) == set(VARIANTS), 'Missing/extra observed plan')
    size = weights['layers'][0]['transfer_payload_bytes']
    require(all(x['transfer_payload_bytes'] == size for x in weights['layers']), 'Heterogeneous layers unsupported')
    token_bytes = 2 * model['num_hidden_layers'] * model['num_key_value_heads'] * (model['hidden_size'] // model['num_attention_heads']) * 2
    plans, capacities = {}, {}
    for variant, ev in evidence['variants'].items():
        require(ev['outputs_equal'] and all(ev['cuda_graph_decode'])
                and all(n > 0 for n in ev['routed_requests_per_member']), 'Incomplete/failed adaptation evidence')
        members = []
        matrix = [[0] * 8 for _ in range(8)]  # [receiver][owner]
        samples = []
        for rank, state in enumerate(ev['members']):
            snap, facts = state['snapshot'], state['log_facts']
            require(all(snap['configuration'][key] == 1 for key in ('tp_size', 'dp_size', 'pp_size'))
                    and snap['configuration']['mem_fraction_static'] == 0.8, 'Mismatched measured topology/memory policy')
            require(snap['member_rank'] == rank and state['member_rank'] == rank, 'Invalid rank order')
            pool = snap['internal_states'][0]['memory_usage']
            capacity = pool['token_capacity']
            require(capacity == facts['final_tokens_logged'], 'Final capacity/log mismatch')
            require(facts['page_size'] == 1 and facts['kv_dtype'] == 'bfloat16', 'Unsupported pool')
            graph = snap['configuration']['cuda_graph_config']['decode']
            require(graph['backend'] == 'full' and graph['max_bs'] == 128 and facts['graph_padding_enabled'],
                    'Expected native padded Graph up to B=128')
            fetch = sorted(ev['plan']['fetch_layers'][str(rank)]) if ev['plan'] else []
            owners = [lid for lid in range(model['num_hidden_layers']) if lid % 8 == rank]
            require(len(fetch) == len(set(fetch)) and len(fetch) % 2 == 0, 'Fetch list must be unique and even')
            require(all(0 <= lid < model['num_hidden_layers'] and lid not in owners for lid in fetch), 'Illegal/owner fetch')
            if ev['plan']:
                layout = ev['runtime_layouts'][rank]
                require(len(layout) == 1 and layout[0]['fetch_layers'] == fetch
                        and layout[0]['owner_layers'] == owners, 'Runtime layout differs from plan')
                require(facts['buffer_slots'] == [2], 'Expected two actual rolling slots')
                c = snap['configuration']
                require((c['sidp_prefetch_policy'], c['sidp_copy_backend'], c['sidp_slot_sync'], c['sidp_coord_mode'])
                        == ('compute', 'dma', 'event', False), 'Unexpected SIDP execution')
            slots = 2 if fetch else 0
            for lid in fetch:
                matrix[rank][lid % 8] += size
            baseline = evidence['variants']['baseline']['members'][rank]['snapshot']['internal_states'][0]['memory_usage']['token_capacity']
            structural = (len(fetch) - slots) * size
            kv_delta = (capacity - baseline) * token_bytes
            member = dict(member_rank=rank, physical_gpu=rank, pp_stage=0, owner_layers=owners,
                resident_layers=sorted(set(range(model['num_hidden_layers'])) - set(fetch)), fetch_layers=fetch,
                slot_for_fetch_index=[i % slots for i in range(len(fetch))], rolling_slots=slots,
                released_parameter_bytes=len(fetch) * size, added_rolling_buffer_bytes=slots * size,
                structural_net_weight_saving_bytes=structural, receive_bytes_per_forward=len(fetch) * size,
                final_kv_tokens=capacity, observed_kv_delta_tokens=capacity - baseline,
                observed_kv_delta_bytes=kv_delta, unattributed_budget_difference_bytes=structural - kv_delta,
                final_pool_tensor_bytes_including_dummy_page=(capacity + facts['page_size']) * token_bytes,
                runtime_memory_usage_reported=pool,
                runtime_memory_usage_interpretation='GiB rounded as exported; weight is the original load metric, not post-release residency; KV token capacity is final',
                effective_request_limit=facts['max_running_requests'],
                request_index_table_bytes=(facts['max_running_requests'] + 1) * (facts['context_len'] + 4) * 4,
                graph_capture_batches=graph['bs'], observed_decode_batches=ev['observed_decode_batches'][rank])
            members.append(member)
            # These are explicit KV-only hypothetical budgets, not a stable-batch prediction.
            for context in scenario_contexts:
                batch = min(capacity // context, facts['max_running_requests'], max(graph['bs']))
                executed = next((x for x in graph['bs'] if x >= batch), None) if batch else None
                samples.append(dict(member_rank=rank, resident_tokens_per_request=context,
                    kv_only_batch_budget=batch, graph_execution_batch=executed,
                    status='estimated_needs_runtime_probe', assumes_no_prefix_sharing=True,
                    excludes='activation/workspace growth, dynamic admission, evolving contexts and runtime stability'))
        plans[variant] = dict(status='derived_and_checked_against_archived_runtime_layout', members=members,
            receiver_owner_bytes_per_receiver_forward=matrix,
            outgoing_bytes_per_one_forward_of_each_receiver=[sum(matrix[r][owner] for r in range(8)) for owner in range(8)],
            outbound_accounting='logical round only; actual source bytes/time = sum(receiver forward rates * per-forward bytes); never use source own forward rate',
            tail_accounting='steady-state receive bytes count each fetched layer once; next-forward cycle0 tail is not an extra full cycle',
            memory_accounting='parameter and buffer byte counts are structural; final KV is prior measured capacity; budget difference is not attributed to a specific allocator/IPC component')
        capacities[variant] = samples
    return plans, dict(status='estimates_only', kv_bytes_per_token_per_service=token_bytes,
        scenarios=capacities, original_step1_observed_boundary=evidence['step1']['capacity_evidence'],
        caveat='Step1 observed B=5 with real scheduler/prefix reuse is not contradicted by a uniform no-sharing budget; SIDP stable batch is still unmeasured.')


def render_report(context, weights, plans, work, capacity):
    size = weights['layers'][0]['transfer_payload_bytes']
    gib = lambda x: f'{x / 2**30:.6f}'
    rows = ['# Qwen2.5-VL-32B info_collect', '',
        '信息已收集，可进入容量实测。结构化产物来自本次读取的模型/输入/代码/硬件，以及固定的历史实验观测；没有新跑推理。', '',
        f'- 64 层 BF16 decoder FFN，每层 {size:,} bytes（{gib(size)} GiB）；每个非空合法 plan 使用两个接收 slots。',
        f'- GQA 单一 full-attention KV pool，每 token {capacity["kv_bytes_per_token_per_service"]:,} bytes；page=1，无 SWA/Mamba。',
        '- 八个独立 TP1/DP1/PP1 服务，compute + DMA + Event、coord_none；owner L%8，owner 常驻，fetch 数为偶数。',
        '- 原生 Step1 不提前退出，原因是缺少可重复饱和证据，不代表已证明增大 batch 有收益。', '',
        '| 方案 | 每卡 fetch | 每卡接收 GiB/forward | 两个 buffer GiB | 结构净节省 GiB | 实测每卡 KV tokens | 实测 KV 增量 GiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, plan in plans.items():
        m = plan['members'][0]
        tokens = [r['final_kv_tokens'] for r in plan['members']]
        deltas = [r['observed_kv_delta_bytes'] for r in plan['members']]
        rows.append(f'| {name} | {len(m["fetch_layers"])} | {gib(m["receive_bytes_per_forward"])} | '
                    f'{gib(m["added_rolling_buffer_bytes"])} | {gib(m["structural_net_weight_saving_bytes"])} | '
                    f'{min(tokens):,}–{max(tokens):,} | {gib(min(deltas))}–{gib(max(deltas))} |')
    rows += ['', '结构净节省与实测 KV 增量不相等，差额保存在 plan_inventory.json；原因尚未逐项归因，容量实验优先使用实测 KV。',
        'A 的 owner 0 为 rank 1–7 提供全部所选 8 层；逻辑上每接收方各跑一次 forward 时，该源出向合计 '
        + gib(plans['plan_a_spread8']['outgoing_bytes_per_one_forward_of_each_receiver'][0]) + ' GiB。独立服务实际步速不一致，不能把它解释成源卡每个自身 forward 的发送量。', '',
        '## 工作负载与容量口径', '',
        f'16 条原始视频请求：prompt tokens {work["summary"]["prompt_tokens"]}；video tokens {work["summary"]["video_tokens"]}。',
        '使用真实响应 usage，包含多模态展开；保留 temperature=0、max_completion_tokens=2048 和 EOS。逻辑 prompt tokens 不等于考虑前缀共享后的新增物理 KV。',
        '原生 Step1 的该负载边界为实际 B=5；适配验收三组 SIDP 仅覆盖 B=1。现有 request 上限 2048，Graph 最大 B=128。',
        'capacity_estimates.json 给出固定总上下文、无前缀共享的 KV-only batch 预算和 Graph padding 档位，全部需要后续实测，不将它们当作稳定 batch 上限。', '',
        '## 精度、来源与未完成项', '',
        'weight_inventory.json 来自真实 safetensors header，融合 gate/up 的运行时形状由已核对且固定 hash 的 BF16 TP1 loader 推导；没有伪称读取了服务内部 tensor 对象或逐字节校验权重内容。',
        'plan_inventory.json 复用已完成实验的 KV 容量、实际布局和内存报告；报告中的 GB 内存日志按代码实际的 GiB 解释，三位小数值保留其原精度。',
        'provenance.json 固定输入、代码、模型 header 和版本指纹。完整产品逐文件字节比较；采集时间、临时目录、进程存活与当前空闲显存不进入确定性产品。',
        '仍需后续取得：SIDP 大 batch 稳定边界、对应激活/workspace 峰值、请求边际 KV/admission、不同分布下真实 forward 吞吐与通信竞争。有效带宽、逐层时间不是本阶段必需项。',
        '本阶段未变更服务或模型代码，未开启运行期协调，未进行分布搜索。']
    return '\n'.join(rows) + '\n'


def collect(args):
    config, evidence_path = load_config(args.config)
    require(not args.out.exists(), 'Output exists; use a fresh run directory')
    evidence = read(evidence_path)
    require(rule_hashes() == evidence['framework_sha256'], 'Framework rule hashes differ; review/rebuild evidence before using this adapter')
    for path, expected in evidence['adaptation_environment']['source_sha256'].items():
        require(digest(Path(path).read_bytes()) == expected, f'Adaptation code changed: {path}')
    model_path = Path(config['model']['path'])
    model = read(model_path / 'config.json')
    require(model['architectures'] == ['Qwen2_5_VLForConditionalGeneration'] and model['num_hidden_layers'] == 64
            and model['hidden_size'] == 5120 and model['intermediate_size'] == 27648
            and model['num_attention_heads'] == 40 and model['num_key_value_heads'] == 8
            and model['max_position_embeddings'] == 128000
            and model['torch_dtype'] == 'bfloat16' and not model['use_sliding_window']
            and model.get('quantization_config') is None, 'Unsupported model configuration')
    expected_config_hash = evidence['verification_environment']['sha256'][str(model_path / 'config.json')]
    require(digest((model_path / 'config.json').read_bytes()) == expected_config_hash, 'Model config changed')
    weights, checkpoint = checkpoint_inventory(model_path, model)
    work = workload(config, evidence)
    plans, capacity = plans_and_capacity(evidence, weights, model, config['capacity_scenarios']['resident_tokens_per_request'])
    current_versions = {key: importlib.metadata.version(key) for key in evidence['verification_environment']['versions']}
    require(current_versions == evidence['verification_environment']['versions'], 'Software versions differ from measured evidence')
    context = dict(schema_version=1, adapter=config['adapter'], status='ready_for_capacity_measurement',
        model=dict(config=model, metadata_status='observed_checkpoint_config'), deployment=config['deployment'],
        hardware=hardware(), execution=dict(prefetch='compute', copy='dma', sync='event', coordination='none',
            native_decode_graph=True, precision='bfloat16', mem_fraction_static=0.8,
            graph_max_batch=128, effective_request_limit=2048, context_length=128000,
            request_limit_status='measured_in_frozen_startup_logs_and_derived_current_rule',
            request_limit_rule='min(max(min(int(K/context_len*512),4096),2048),K//2) when no explicit limit'),
        sharing=dict(module='decoder_ffn', owner_rule='L%8 (PP1)', owner_always_resident=True,
            fetch_count_multiple=2, zero_fetch_has_no_slots=True, nonempty_fetch_slots=2,
            resident_rule='all decoder layers minus fetched layers', ordering='sorted layer IDs',
            excluded_modules=['attention', 'vision', 'embedding', 'lm_head', 'norm'],
            topology_scope='PP1 measured; PP not claimed tested'),
        cache=dict(kind='single_full_attention_GQA_pool', dtype='bfloat16', layers=64, kv_heads=8, head_dim=128,
            bytes_per_token=capacity['kv_bytes_per_token_per_service'], page_size=1, dummy_pages=1,
            pool_allocation_rule='(final_token_capacity + 1) * bytes_per_token',
            request_index_rule='(request_limit + 1) * (context_length + 4) * 4 bytes; separate from KV storage',
            nominal_static_fraction_is_not_free_memory=True,
            budget_rule='available_memory_after_load_and_SIDP - pre_model_load_memory*(1-mem_fraction_static)',
            prefix_cache_enabled=True, dynamic_admission_must_be_measured=True),
        step1=evidence['step1'],
        data_files=['weight_inventory.json', 'plan_inventory.json', 'workload.json', 'capacity_estimates.json', 'provenance.json'],
        unknowns=['SIDP stable batch >1', 'marginal KV demand with prefix sharing and admission',
                  'activation/workspace peak at larger batch', 'attribution of structural saving vs KV delta gap',
                  'effective DMA bandwidth under concurrent real compute', 'optimal layer distribution'],
        predicts_sidp_throughput_gain=False)
    provenance = dict(schema_version=1, observations_sha256=digest(evidence_path.read_bytes()),
        collector_sha256=digest(Path(__file__).read_bytes()),
        model_config_sha256=expected_config_hash, checkpoint=checkpoint,
        input_sample_sha256=work['sample_sha256'], framework_sha256=rule_hashes(), versions=current_versions,
        base_sglang_commit=evidence['verification_environment']['sglang_base_commit'],
        source_experiment_file_sha256=evidence['source_file_sha256'],
        tensor_contents_hashed=False,
        interpretation='Historical measurements are fixed inputs, not regenerated benchmark samples; collection never reads its own golden.')
    # Validate all fixed rule-derived limits against measured values, rather than silently assuming them.
    for plan in plans.values():
        for m in plan['members']:
            k = m['final_kv_tokens']
            derived_limit = min(max(min(int(k / model['max_position_embeddings'] * 512), 4096), 2048), k // 2)
            require(m['effective_request_limit'] == derived_limit == 2048, 'Request sizing rule differs from measurement')
    products = args.out / 'products'
    for name, value in dict(candidate_context=context, weight_inventory=weights, plan_inventory=plans,
                            workload=work, capacity_estimates=capacity, provenance=provenance).items():
        write(products / f'{name}.json', value)
    (products / 'report.md').write_text(render_report(context, weights, plans, work, capacity))
    checks = []
    for url in config.get('runtime_checks', {}).get('service_urls', []):
        try:
            with urllib.request.urlopen(url + '/get_server_info', timeout=10) as response:
                info = json.load(response)
            checks.append(dict(url=url, reachable=True, model=info.get('model_path'),
                final_tokens=info.get('max_total_num_tokens'),
                effective_request_limit=[s.get('effective_max_running_requests_per_dp') for s in info.get('internal_states', [])]))
        except (OSError, ValueError) as error:
            checks.append(dict(url=url, reachable=False, reason=type(error).__name__))
    write(args.out / 'runtime_checks.json', dict(golden_compared=False, checks=checks,
        note='Optional live read-only checks; current process liveness/capacity is not a frozen experiment input.'))
    print(json.dumps(dict(products=str(products), files=sorted(p.name for p in products.iterdir()),
                         ffn_layer_bytes=weights['layers'][0]['transfer_payload_bytes'],
                         kv_bytes_per_token=capacity['kv_bytes_per_token_per_service']), ensure_ascii=False))


def compare(actual, golden):
    require(actual.is_dir() and golden.is_dir(), 'Both product directories must exist')
    a = {str(p.relative_to(actual)): p for p in actual.rglob('*') if p.is_file()}
    g = {str(p.relative_to(golden)): p for p in golden.rglob('*') if p.is_file()}
    require(bool(g), 'Empty golden is not valid')
    differences = []
    for name in sorted(a.keys() | g.keys()):
        if name not in a:
            differences.append(dict(file=name, reason='missing_actual'))
        elif name not in g:
            differences.append(dict(file=name, reason='unexpected_actual'))
        elif a[name].read_bytes() != g[name].read_bytes():
            differences.append(dict(file=name, reason='bytes_differ'))
    return dict(equal=not differences, compared_files=len(g), differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze = sub.add_parser('freeze-inputs')
    freeze.add_argument('--step1-run', required=True, type=Path)
    freeze.add_argument('--adaptation-run', required=True, type=Path)
    freeze.add_argument('--out', required=True, type=Path)
    run = sub.add_parser('collect')
    run.add_argument('--config', required=True, type=Path)
    run.add_argument('--out', required=True, type=Path)
    run.add_argument('--sync-files', nargs='*', default=[], help='Explicit transport files; ignored by collector')
    check = sub.add_parser('compare')
    check.add_argument('--actual', required=True, type=Path)
    check.add_argument('--golden', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'freeze-inputs':
        freeze_inputs(args)
    elif args.command == 'collect':
        collect(args)
    else:
        result = compare(args.actual, args.golden)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result['equal'] else 1)


if __name__ == '__main__':
    main()
