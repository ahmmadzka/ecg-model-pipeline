import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import study
import study_archive

def result(name):
    return dict(parameter_count=study.MODELS[name]['parameters'],
                checkpoints={'macro_f1':{'validation':{'macro_f1':.9,'CE':.3}}})

class ArchitectureTests(unittest.TestCase):
    def test_tie_and_roster(self):
        results={n:result(n) for n in study.MODELS}
        winners=study.finalists(results)
        self.assertEqual(winners,['mobilenet_width035','lstm_2x192'])
        results['lstm_2x560']['checkpoints']['macro_f1']['validation']['CE']=.2
        self.assertEqual(study.finalists(results)[1],'lstm_2x560')
        self.assertEqual(len(set(study.roster(winners))),14)

    def test_controller_restart_freezes_winners_and_keeps_completed_runs(self):
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            completed={}
            def job(n,s):
                key=(n,s)
                if key not in completed:
                    completed[key]=result(n) if n in study.MODELS else {}
                return completed[key]
            with (patch.object(study,'ROOT',root),patch.object(study,'verify'),
                  patch.object(study,'project_lock',return_value=nullcontext()),
                  patch.object(study,'fingerprint',return_value={'runtime':{}}),
                  patch.object(study,'run_job',side_effect=job),
                  patch.object(study_archive,'export_results',return_value='export.zip')):
                study.save(root/'ACCEPTANCE.json',{'runtime':{}})
                study.controller()
                self.assertEqual(len(completed),14)
                study.controller()
                self.assertEqual(study.read(root/'QUEUE.json')['status'],'COMPLETE')
                self.assertEqual(len(completed),14)
                study.save(root/'FINALISTS.json',['other'])
                with self.assertRaises(RuntimeError):study.controller()

    def test_absent_vm_baseline_and_invalid_name(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(study,'ROOT',Path(temp)/'study'):
            with patch.dict(os.environ,{'ECG_BASELINE_SESSION':''}):
                self.assertIsNone(study.legacy_path(study.FIRST))
            with patch.dict(os.environ,{'ECG_BASELINE_SESSION':'../other'}):
                with self.assertRaises(ValueError):study.legacy_path(study.FIRST)

    def test_expected_legacy_identity_and_gpu(self):
        from worker import verify_result
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'study'; old=root.parent/'previous'
            d=old/'runs'/study.directory(study.BASE,study.FIRST).name
            env={'image':'sha256:fixture','gpu':'GPU-1, model, memory, driver','packages':{'keras':'test'}}
            study.save(old/'RUNTIME_ENVIRONMENT.json',env)
            study.save(root/'RUNTIME_ENVIRONMENT.json',env)
            study.save(old/'PRELAUNCH.json',{'protocol':'VM_REPRODUCTION_V1'})
            record={'seed':study.FIRST,'config':study.canonical(study.BASE)}
            study.save(d/'RESULT.json',record)
            with (patch.object(study,'ROOT',root),patch.object(study,'sha',return_value='input'),
                  patch.dict(os.environ,{'ECG_BASELINE_SESSION':''}),
                  patch('worker.verify_result',return_value=record) as verify):
                self.assertEqual(study.legacy_path(study.FIRST),d)
                self.assertEqual(len(verify.call_args.args[1]),64)
                study.save(old/'RUNTIME_ENVIRONMENT.json',dict(env,gpu='GPU-other, other'))
                with self.assertRaises(ValueError):study.legacy_path(study.FIRST)
