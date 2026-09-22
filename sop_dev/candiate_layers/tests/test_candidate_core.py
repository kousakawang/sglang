import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from candidate_core import make_plan, scan_decisions, screening_point, confirm_capacity, summarize_member


class CandidateRules(unittest.TestCase):
    def test_all_legal_plans_preserve_owners_and_balance_sources(self):
        for n in range(2,57,2):
            plan=make_plan(64,8,n)
            outgoing=[0]*8
            for rank,layers in plan['fetch_layers'].items():
                self.assertEqual(len(set(layers)),n)
                self.assertEqual(layers,sorted(layers))
                self.assertTrue(all(0<=l<64 and l%8!=int(rank) for l in layers))
                for layer in layers:outgoing[layer%8]+=1
            self.assertEqual(outgoing,[n]*8)

    def point(self,n,dominant=True,gain=False,valid=True):
        return dict(fetch_count=n,communication_dominated=dominant,exceeds_baseline=gain,capacity_valid=valid)

    def test_covered_region_does_not_early_stop(self):
        result=scan_decisions([self.point(n,False) for n in [2,4,6]],[2,4,6,8])
        self.assertFalse(result['stop']);self.assertEqual(result['next_count'],8)
        self.assertEqual(result['consecutive_failures'],0)

    def test_gain_resets_then_three_valid_failures_stop(self):
        points=[self.point(2),self.point(4),self.point(6,gain=True),self.point(8),self.point(10),self.point(12)]
        result=scan_decisions(points,list(range(2,17,2)))
        self.assertEqual(result['reason'],'three_consecutive_reference_failures')
        self.assertEqual(result['untested_counts'],[14,16])

    def test_invalid_capacity_is_not_a_third_failure(self):
        result=scan_decisions([self.point(2),self.point(4),self.point(6,valid=False)],[2,4,6,8])
        self.assertEqual(result['reason'],'capacity_unresolved')
        self.assertEqual(result['consecutive_failures'],2)

    def test_unmeasured_gap_prevents_counting_nonadjacent_failures(self):
        result=scan_decisions([self.point(2),self.point(6),self.point(8)],[2,4,6,8])
        self.assertEqual(result['next_count'],4)
        self.assertFalse(result['stop'])

    def test_net_saving_is_not_communication_bytes(self):
        p=screening_point(8,[5,6],dict(batches=[3,3],forward_ms=[10,12]),100,100000,90000)
        self.assertEqual(p['receive_bytes_per_forward'],800)
        self.assertEqual(p['structural_net_saving_bytes'],600)
        self.assertAlmostEqual(p['optimistic_tokens_per_second'],1000)
        self.assertFalse(p['communication_dominated'])

    def test_all_members_must_enter_communication_region(self):
        p=screening_point(8,[5,6],dict(batches=[3,3],forward_ms=[5,12]),100,100000,90000)
        self.assertFalse(p['communication_dominated'])

    def test_failed_http_and_missing_member_cannot_confirm_capacity(self):
        trial=dict(trial='a',returncode=0,all_requests_succeeded=True,concurrency=64,
                   members=[dict(valid=True,batch=5,final_kv_tokens=50000)]*8)
        other=copy.deepcopy(trial);other.update(trial='b',concurrency=80)
        self.assertTrue(confirm_capacity([trial,other],8)['valid'])
        other['all_requests_succeeded']=False
        self.assertFalse(confirm_capacity([trial,other],8)['valid'])
        other['all_requests_succeeded']=True;other['members']=other['members'][:-1]
        self.assertFalse(confirm_capacity([trial,other],8)['valid'])

    def test_routing_range_keeps_upper_endpoint_but_rejects_growing_ceiling(self):
        a=dict(trial='a',returncode=0,all_requests_succeeded=True,concurrency=64,
               members=[dict(valid=True,batch=b,final_kv_tokens=50000) for b in [5,4]])
        b=copy.deepcopy(a);b.update(trial='b',concurrency=80)
        b['members'][0]['batch']=4;b['members'][1]['batch']=5
        self.assertFalse(confirm_capacity([a,b],2,0)['valid'])
        result=confirm_capacity([a,b],2,1)
        self.assertTrue(result['valid']);self.assertEqual(result['batches'],[5,5])
        self.assertEqual(result['batch_intervals'],[[4,5],[4,5]])
        b['members'][0]['batch']=6
        self.assertFalse(confirm_capacity([a,b],2,1)['valid'])

    def sample_rows(self):
        row=dict(kind='decode',trial='t',occurrence=64,batch_size=5,waiting=4,
                 retracted_total=0,cuda_graph=True,executed_batch=8,seq_lens=[14000]*5,
                 max_total_tokens=50000,max_running_requests=2048,forward_ms=37,
                 pool=dict(full_token_usage=.95,full_available_size=2000,full_evictable_size=500))
        return [copy.deepcopy(row) for _ in range(80)]

    def thresholds(self):
        return dict(warmup_decode_steps=32,min_samples_at_boundary=24,
                    min_boundary_fraction=.02,min_queued_samples=64,min_kv_usage=.9)

    def test_transient_max_and_graph_padding_do_not_inflate_capacity(self):
        rows=self.sample_rows();rows[-1]['batch_size']=10;rows[-1]['executed_batch']=16
        result=summarize_member(rows,'t',self.thresholds())
        self.assertTrue(result['valid']);self.assertEqual(result['batch'],5)
        self.assertEqual(result['batch_max'],10);self.assertEqual(result['graph_batches'],[8])

    def test_no_waiting_work_is_not_a_capacity_boundary(self):
        rows=self.sample_rows()
        for row in rows:row['waiting']=0
        self.assertFalse(summarize_member(rows,'t',self.thresholds())['valid'])

    def test_request_cap_and_retraction_prevent_false_capacity(self):
        rows=self.sample_rows()
        for row in rows:row['max_running_requests']=5
        self.assertIn('request_limit_reached',summarize_member(rows,'t',self.thresholds())['reasons'])
        rows=self.sample_rows();rows[-1]['retracted_total']=1
        self.assertIn('request_retraction',summarize_member(rows,'t',self.thresholds())['reasons'])

    def test_retraction_before_first_sample_is_still_counted(self):
        rows=self.sample_rows()
        for row in rows:
            row['retracted_total']=12
            row['retracted_since_trial_start']=2
        result=summarize_member(rows,'t',self.thresholds())
        self.assertIn('request_retraction',result['reasons'])
        self.assertEqual(result['retract_delta'],2)

    def test_retraction_after_last_decode_sample_is_still_counted(self):
        rows=self.sample_rows()
        rows.append(dict(kind='retraction',trial='t',count=1))
        self.assertIn('request_retraction',summarize_member(rows,'t',self.thresholds())['reasons'])


if __name__=='__main__':unittest.main()
