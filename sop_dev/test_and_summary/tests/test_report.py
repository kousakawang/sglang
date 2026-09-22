"""CPU-only regressions for real-evidence replay and rank/buffer semantics."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE / 'scripts'))
from business_core import layout, load_best3, read, sha, write
from build_report import build, collect
from render_report import layout_svg

CASE = STAGE / 'tests' / 'qwen2_5_vl_32b_replay'
SOURCE = CASE / 'inputs' / 'business_evidence'
PRODUCTS = CASE / 'inputs' / 'distribution_products'


class BusinessReportTests(unittest.TestCase):
    def test_real_compact_replay_matches_golden_and_leaves_input_unchanged(self):
        before = {str(p): sha(p) for p in (CASE / 'inputs').rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'products'
            result = build(SOURCE, PRODUCTS, out, 'compact')
            self.assertEqual(result['recommended_variant'], 'n06_single_uniform')
            self.assertAlmostEqual(result['variants'][1]['gain_percent'], 9.524758629858198)
            self.assertEqual(result['total_requests'], 2048)
            self.assertEqual(result['variants'][0]['retractions'], 2)
            self.assertEqual([r['retractions'] for r in result['variants'][1:]], [0, 0, 0])
            expected = {str(p.relative_to(CASE / 'golden')): p.read_bytes() for p in (CASE / 'golden').rglob('*') if p.is_file()}
            actual = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob('*') if p.is_file()}
            self.assertTrue(expected)
            # Frozen v1 data and individual figures stay byte-identical; v2 only
            # reformats Markdown and adds the combined figure and replay configs.
            for name, content in expected.items():
                if name != 'report.md': self.assertEqual(actual[name],content,name)
            extra = {'figures/layout_comparison.svg'} | {f'retest/{n}.json' for n in ['baseline',*result['business_ranking'],'all']}
            self.assertEqual(set(actual)-set(expected),extra)
            from run_business import load_config
            with patch.dict(sys.modules, {'yaml': types.SimpleNamespace(safe_load=json.loads)}):
                for name in ['baseline',*result['business_ranking'],'all']:
                    config = load_config(out/'retest'/f'{name}.json')
                    self.assertEqual(config['workload'],result['config']['workload'])
                    self.assertEqual(config['measurement'],result['config']['measurement'])
                    self.assertEqual(config['service'],result['config']['service'])
                    self.assertEqual(config['comparison']['blocks'],[b for b in result['config']['comparison']['blocks'] if name == 'all' or b['variant'] == name])
                    for variant, path in config['comparison']['plans'].items():
                        self.assertEqual(sha(path),sha(out/'plans'/f'{variant}.json'))
        self.assertEqual(before, {str(p): sha(p) for p in (CASE / 'inputs').rglob('*') if p.is_file()})

    def test_buffers_follow_fetch_order_not_layer_or_owner_parity(self):
        plan = read(load_best3(PRODUCTS)['n06_single_uniform'])
        result = layout(plan)
        # rank0's fetch layer IDs are all odd and all sourced from rank1.
        r0 = result['ranks'][0]
        self.assertEqual(r0['fetch_layers'], [1, 9, 17, 33, 41, 49])
        self.assertEqual(r0['recv_buffers'], [1, 2, 1, 2, 1, 2])
        self.assertEqual(r0['source_ranks'], [1]*6)
        # Source zero must remain a digit, not be mistaken for a falsey/local value.
        r7 = result['ranks'][7]
        self.assertEqual(r7['cells'][0]['symbol'], '0')
        self.assertEqual(r7['cells'][0]['recv_buffer'], 1)
        for rank in result['ranks']:
            self.assertTrue(all(c['symbol'] == 'C' for c in rank['cells'] if c['owner_resident']))

    def test_svg_contains_all_cells_and_three_red_three_blue_fetches_per_rank(self):
        plan = layout(read(load_best3(PRODUCTS)['n06_multi_uniform']))
        root = ET.fromstring(layout_svg('multi', plan))
        cells = [e for e in root.iter() if 'data-layer' in e.attrib]
        self.assertEqual(len(cells), 8*64)
        for rank in range(8):
            row = [e for e in cells if e.attrib['data-rank'] == str(rank)]
            self.assertEqual([sum(e.attrib['data-buffer'] == str(b) for e in row) for b in (0, 1, 2)], [58, 3, 3])
            for e in row:
                text = next(c for c in e if c.tag.endswith('text'))
                expected_color = {'0':'#64748b', '1':'#c62828', '2':'#1565c0'}[e.attrib['data-buffer']]
                self.assertEqual(text.attrib['fill'], expected_color)
        self.assertEqual(plan['receivers_per_source'], [6]*8)
        single = layout(read(load_best3(PRODUCTS)['n06_single_uniform']))
        self.assertEqual(single['receivers_per_source'], [1]*8)

    def test_changed_manifest_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'evidence'
            shutil.copytree(SOURCE, target)
            (target / 'config.json').write_text('{}')
            # Direct manifest validation happens before producing any products.
            from build_report import check_manifest
            with self.assertRaisesRegex(ValueError, 'Evidence hash mismatch'):
                check_manifest(target)

    def test_a_different_legal_plan_cannot_be_drawn_as_the_executed_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'distribution'
            shutil.copytree(PRODUCTS, target)
            path = load_best3(target)['n06_single_uniform']
            p = read(path)
            p['fetch_layers']['0'][-1] = 57  # legal alternate position, same owner/count
            write(path, p)
            with self.assertRaisesRegex(ValueError, 'Selected/executed plan mismatch'):
                collect(SOURCE, target, 'compact')

    def test_partial_top3_and_owner_fetch_are_rejected(self):
        p = read(load_best3(PRODUCTS)['n06_single_uniform'])
        invalid = copy.deepcopy(p)
        invalid['fetch_layers']['0'][0] = 0
        with self.assertRaisesRegex(ValueError, 'own owner'):
            layout(invalid)
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            write(target / 'ranking.json', dict(complete=True, selection_ready=False, top3=[]))
            with self.assertRaisesRegex(ValueError, 'three completed'):
                load_best3(target)

    def test_live_runner_expands_exact_best3_and_rejects_report_only(self):
        from run_business import load_config
        config = read(SOURCE / 'config.json')
        config['task']['mode'] = 'measure'
        config['inputs']['distribution_products'] = str(PRODUCTS)
        config['comparison'] = dict(candidate_repetitions=2)
        # JSON is valid YAML. Substitute only the optional YAML parser so the
        # runner's config normalization is tested on stdlib-only machines.
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'yaml': types.SimpleNamespace(safe_load=json.loads)}):
            path = Path(temp) / 'config.yaml'
            write(path, config)
            normalized = load_config(path)
            names = list(load_best3(PRODUCTS))
            self.assertEqual(list(normalized['comparison']['plans']), names)
            self.assertEqual([b['variant'] for b in normalized['comparison']['blocks']], ['baseline', *names, 'baseline'])
            config['task']['mode'] = 'report_only'
            write(path, config)
            with self.assertRaisesRegex(ValueError, 'only measures'):
                load_config(path)


if __name__ == '__main__':
    unittest.main()
