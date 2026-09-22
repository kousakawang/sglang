"""Synthetic unit fixtures only; never used as benchmark evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).parents[1]/'sidp-decode-step1/scripts/step1_report.py'
spec=importlib.util.spec_from_file_location('report',path)
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


class ReportTests(unittest.TestCase):
    def test_window_totals_not_mean_of_rates(self):
        rows=[dict(kind='static_replay',batch_size=2,executed_batch=2,cuda_graph=True,
                   trial='r1',seq_lens=[100,100],logits_allclose=True,argmax_equal=True,
                   replays=n,elapsed_ms=t,forward_equivalent_tokens=2*n)
              for n,t in [(1,10),(9,180)]]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'trace.1.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            points,_=report.summarize(root)
        self.assertAlmostEqual(points[0]['tokens_per_second'],20000/190)
        self.assertEqual(points[0]['independent_trials'],1)

    def points(self):
        return [dict(batch_size=b,executed_batch=b,context_bucket_start=0,cuda_graph=True,independent_trials=3,
                     windows=9,q_trial_cv=.01,context_p50=100,context_p90=105,
                     q_trial_min=100,q_trial_max=102) for b in (2,3,4)]

    def evidence(self):
        return dict(confirmed=True,largest_stable_batch=4,source_trials=['c8'],reason='test fixture',
                    required_context_bucket_starts=[0])

    def test_exit_requires_confirmed_boundary_and_coverage(self):
        self.assertEqual(report.decide(self.points(),None,.05,.03)['action'],'do_not_early_exit')
        self.assertEqual(report.decide(self.points(),self.evidence(),.05,.03)['action'],'early_exit')
        e=self.evidence();e['required_context_bucket_starts']=[0,2048]
        self.assertEqual(report.decide(self.points(),e,.05,.03)['action'],'do_not_early_exit')

    def test_noise_and_single_trial_prevent_exit(self):
        for field,value in [('independent_trials',1),('q_trial_cv',.1),('context_p90',200)]:
            points=self.points();points[-1][field]=value
            self.assertEqual(report.decide(points,self.evidence(),.05,.03)['action'],'do_not_early_exit')

    def test_cumulative_growth_is_not_plateau(self):
        points=self.points()
        for p,q in zip(points,[100,103,106]):p.update(q_trial_min=q,q_trial_max=q)
        self.assertEqual(report.decide(points,self.evidence(),.05,.03)['action'],'do_not_early_exit')

    def test_graph_padding_jump_does_not_prove_saturation(self):
        points=self.points();points[-1]['executed_batch']=8
        self.assertEqual(report.decide(points,self.evidence(),.05,.03)['action'],'do_not_early_exit')


if __name__=='__main__':unittest.main()
