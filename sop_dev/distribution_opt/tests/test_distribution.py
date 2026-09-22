import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from distribution_core import (make_plan, validate_plan, ideal_forward_ms, matched_comparison,
    selection_scores, FAMILIES, spacing_check, repair_adjacent_fetches, make_candidates)


class DistributionTests(unittest.TestCase):
    def test_all_complete_plans_have_balanced_sources_and_no_owner_fetch(self):
        layouts=[]
        for n in (4,6):
            for family in FAMILIES:
                p=make_plan(64,8,n,family); info=validate_plan(p,64,8,n)
                self.assertEqual(info['outgoing_layer_counts'],[n]*8)
                if family.startswith('single'):
                    self.assertEqual(info['receivers_per_owner'],[1]*8)
                else:
                    self.assertGreater(max(info['receivers_per_owner']),1)
                layouts.append(str(p['fetch_layers']))
        self.assertEqual(len(set(layouts)),8)

    def test_fixed_owner_and_tail_tradeoff(self):
        self.assertEqual(make_plan(64,8,4,'single_uniform')['fetch_layers']['0'],[1,17,33,49])
        for n in (4,6):
            a=make_plan(64,8,n,'single_uniform'); b=make_plan(64,8,n,'single_tail')
            for rank in range(8):
                self.assertEqual({l%8 for l in a['fetch_layers'][str(rank)]},{(rank+1)%8})
                self.assertLess(b['fetch_layers'][str(rank)][-1],a['fetch_layers'][str(rank)][-1])

    def test_reject_owner_and_unbalanced_mutations(self):
        p=make_plan(64,8,4,'single_uniform'); p['fetch_layers']['0'][0]=0
        with self.assertRaises(ValueError): validate_plan(p,64,8,4)
        p=make_plan(64,8,4,'single_uniform'); p['fetch_layers']['0'][0]=2
        with self.assertRaises(ValueError): validate_plan(p,64,8,4)
        with self.assertRaises(ValueError): make_plan(64,8,3,'single_uniform')

    def test_proxy_waits_for_end_forward_tail(self):
        # Two fetched layers at the end: f1 is ready, next f0 is released after f0.
        self.assertEqual(ideal_forward_ms([8,9],10,1,5),14)
        # Widely spaced short copies can be entirely covered by computation.
        self.assertEqual(ideal_forward_ms([0,4],10,1,1),10)

    def test_matching_removes_batch_mix_confounder(self):
        # Same within-cell times but opposite sample mixes must match identically.
        def result(a,b):
            return dict(trials=[dict(trial='r1',decode=dict(members=[dict(strata=[
                dict(key=[4,4,13],samples=a,sum_forward_ms=10*a),
                dict(key=[6,8,13],samples=b,sum_forward_ms=20*b)])]))])
        rules=dict(min_common_stratum_samples=1,min_common_coverage=.5,context_bucket_tokens=1024)
        result=matched_comparison({'a':result(90,10),'b':result(10,90)},rules)
        self.assertTrue(result['valid'])
        self.assertEqual(result['results']['a'][0]['normalized_group_token_s'],result['results']['b'][0]['normalized_group_token_s'])
        self.assertEqual(result['results']['a'][0]['weighted_forward_ms'],15)

    def test_selection_rejects_low_coverage_despite_fast_raw_score(self):
        raw={'a':dict(valid=True,mean=9999,retractions=0)}
        matched={'4':dict(valid=False,results={'a':[dict(normalized_group_token_s=1200,coverage=.2)]})}
        out=selection_scores(raw,matched)
        self.assertFalse(out['a']['valid'])
        self.assertEqual(out['a']['mean'],1200)

    def test_repair_preserves_runtime_contract_and_matches_measured_plan(self):
        original = make_plan(64,8,6,'multi_uniform'); saved = copy.deepcopy(original)
        repaired, audit = repair_adjacent_fetches(original)
        measured = Path(__file__).parent/'qwen2_5_vl_32b_wrapper/gap_repair/reference/inputs/n06_multi_gap_repaired.json'
        import json
        self.assertEqual(repaired['fetch_layers'],json.loads(measured.read_text())['fetch_layers'])
        self.assertEqual(original,saved)
        self.assertEqual(audit['before']['flagged_ranks'],[2,3,5,6])
        self.assertEqual(audit['after']['flagged_ranks'],[])
        self.assertEqual(len(audit['changed_positions']),6)
        self.assertEqual(validate_plan(original,64,8,6),validate_plan(repaired,64,8,6))
        for rank in range(8):
            a,b = original['fetch_layers'][str(rank)],repaired['fetch_layers'][str(rank)]
            self.assertEqual([a[0],a[-1]],[b[0],b[-1]])
            self.assertEqual([x%8 for x in a],[x%8 for x in b])
            self.assertGreaterEqual(min(y-x for x,y in zip(b,b[1:])),9)
            if rank not in [2,3,5,6]: self.assertEqual(a,b)

    def test_keep_pair_control_and_add_only_n06_repair(self):
        legacy,_ = make_candidates(64,8,[4,6])
        plans,checks = make_candidates(64,8,[4,6],gap_repair=dict(enabled=True,families=['multi_uniform']))
        self.assertEqual(set(plans)-set(legacy),{'n06_multi_gap_repaired'})
        for name,plan in legacy.items(): self.assertEqual(plans[name],plan)
        self.assertEqual(checks['checks']['n04_multi_uniform']['status'],'no_adjacent_fetches')
        self.assertEqual(checks['checks']['n06_multi_pairs']['status'],'retained_control_family')
        self.assertTrue(spacing_check(plans['n06_multi_pairs'])['flagged_ranks'])

    def test_infeasible_repair_keeps_original_and_reports_reason(self):
        plan = make_plan(6,3,2,'multi_uniform'); saved = copy.deepcopy(plan)
        repaired,audit = repair_adjacent_fetches(plan)
        self.assertIsNone(repaired)
        self.assertEqual(audit['status'],'no_feasible_repair')
        self.assertEqual(plan,saved)


if __name__=='__main__': unittest.main()
