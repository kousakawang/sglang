"""CPU-only evidence and layout contracts for the final business comparison."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_plan(plan, layers, world, count):
    if layers % world or count < 2 or count % 2:
        raise ValueError('This adapter requires equal owner sets and positive even fetch counts')
    if set(plan['fetch_layers']) != {str(r) for r in range(world)}:
        raise ValueError('Plan must cover every rank')
    matrix = [[0] * world for _ in range(world)]
    for rank in range(world):
        fetch = plan['fetch_layers'][str(rank)]
        if len(fetch) != count or fetch != sorted(set(fetch)):
            raise ValueError('Expected sorted, distinct, equal-count fetch layers')
        if any(type(layer) is not int or not 0 <= layer < layers or layer % world == rank for layer in fetch):
            raise ValueError('Invalid layer or attempt to fetch own owner layer')
        for layer in fetch:
            matrix[rank][layer % world] += 1
    return matrix


def load_best3(products):
    """Use the producer's explicit top3 order, not a filename glob ranking."""
    products = Path(products)
    ranking = read(products / 'ranking.json')
    names = ranking.get('top3', [])
    if not ranking.get('complete') or not ranking.get('selection_ready') or len(names) != 3 or len(set(names)) != 3:
        raise ValueError('distribution_opt must hand off three completed, selected plans')
    result = {}
    for index, name in enumerate(names, 1):
        if not isinstance(name, str) or not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('Unsafe variant name')
        path = products / 'top3' / f'{index}_{name}.json'
        p = read(path)
        meta = p['meta']
        if meta.get('owner_rule') != 'layer_id % world':
            raise ValueError('An explicit owner adapter is required for this plan')
        validate_plan(p, meta['num_layers'], meta['dp_size'], meta['fetch_count'])
        result[name] = path
    return result


def layout(plan):
    """A cell is a compute position, not a DMA start timestamp."""
    meta = plan['meta']
    layers, world, count = meta['num_layers'], meta['dp_size'], meta['fetch_count']
    matrix = validate_plan(plan, layers, world, count)
    ranks = []
    for rank in range(world):
        fetch = plan['fetch_layers'][str(rank)]
        by_layer = {layer: index for index, layer in enumerate(fetch)}
        cells = [dict(layer_id=l, symbol=str(l % world) if l in by_layer else 'C',
                      source_rank=l % world if l in by_layer else None,
                      recv_buffer=by_layer[l] % 2 + 1 if l in by_layer else None,
                      owner_resident=l % world == rank) for l in range(layers)]
        ranks.append(dict(rank=rank, cells=cells, fetch_layers=fetch,
            source_ranks=[l % world for l in fetch], recv_buffers=[i % 2 + 1 for i in range(count)],
            first_fetch_layer=fetch[0], trailing_resident_layers=layers - 1 - fetch[-1],
            text=''.join(c['symbol'] if len(c['symbol']) == 1 else '[' + c['symbol'] + ']' for c in cells)))
    return dict(num_layers=layers, world_size=world, family=meta['family'], fetch_count=count,
        buffer_rule='fetch ordinal j % 2: recv_buffer_1 = slot0, recv_buffer_2 = slot1',
        buffer_mapping_evidence='derived from the depth-2 framework schedule; not a measured DMA timeline',
        ranks=ranks, receiver_to_source_layer_counts=matrix,
        source_outgoing_layer_counts=[sum(row[o] for row in matrix) for o in range(world)],
        receivers_per_source=[sum(row[o] > 0 for row in matrix) for o in range(world)])
