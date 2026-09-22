import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from capacity_probe import install


class ProbeRetraction(unittest.TestCase):
    def test_counts_actual_retractions_and_resets_trial_origin(self):
        # Exercise the hook against the inspected public method signatures;
        # no model forward or CUDA call is needed to count scheduler returns.
        class Scheduler:
            def run_batch(self, batch):
                return batch

        class ModelRunner:
            def forward(self, batch):
                return batch

        class ScheduleBatch:
            def retract_decode(self, count):
                return list(range(count)), .25, []

        modules={
            'torch':types.ModuleType('torch'),
            'sglang.srt.managers.scheduler':types.SimpleNamespace(Scheduler=Scheduler),
            'sglang.srt.managers.schedule_batch':types.SimpleNamespace(ScheduleBatch=ScheduleBatch),
            'sglang.srt.model_executor.model_runner':types.SimpleNamespace(ModelRunner=ModelRunner),
        }
        prefill=types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda:False))
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules,modules):
            root=Path(temp)
            install(dict(directory=temp,rank=0))
            control=root/'control.json'
            control.write_text(json.dumps(dict(phase='capacity',trial='first')))
            Scheduler().run_batch(prefill)
            first=ScheduleBatch().retract_decode(2)
            self.assertEqual(first,([0,1],.25,[]))
            ScheduleBatch().retract_decode(1)
            control.write_text(json.dumps(dict(phase='capacity',trial='second')))
            Scheduler().run_batch(prefill)
            ScheduleBatch().retract_decode(1)
            rows=[json.loads(line) for path in root.glob('trace.*.jsonl') for line in path.read_text().splitlines()]
            self.assertEqual([r['count'] for r in rows],[2,1,1])
            self.assertEqual([r['retracted_total'] for r in rows],[2,3,4])
            self.assertEqual([r['retracted_since_trial_start'] for r in rows],[2,3,1])
            self.assertEqual([r['trial'] for r in rows],['first','first','second'])


if __name__=='__main__':unittest.main()
