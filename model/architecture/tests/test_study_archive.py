"""Round trip a portable handoff with synthetic records; no research admission."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import study
from study_archive import export_results,import_results

class ArchiveTest(unittest.TestCase):
    def test_round_trip_and_checksum_failure(self):
        import numpy as np
        import tensorflow as tf
        import common
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cache=root/'cache'
            records=[dict(dataset='ptbxl',split='validation',primary=True,offset=0,record_id=str(i)) for i in range(773)]
            for name,value in [('COHORT.json',records),('TRAINING_RECIPE.json',{'statistics':{'mean_mV':0.,'population_std_mV':1.}})]:
                study.save(cache/name,value)
            np.save(cache/'physical.npy',np.zeros((1000,1)))
            study.save(cache/'MANIFEST.json',{n:study.sha(cache/n) for n in ['physical.npy','COHORT.json','TRAINING_RECIPE.json']})
            study.save(cache/'REFERENCE_MANIFEST.json',study.read(cache/'MANIFEST.json'))
            study.save(cache/'PREPROCESS_VERIFIED.json',{'status':'PASS'})
            for name in ['ACCEPTANCE.json','RUNTIME_ENVIRONMENT.json','ADMISSION_LEDGER.jsonl','FINALISTS.json']:
                study.save(root/name,{})
            d=root/'models';d.mkdir()
            inp=tf.keras.Input((1000,1))
            model=tf.keras.Model(inp,tf.keras.layers.Dense(3,activation='softmax')(tf.keras.layers.GlobalAveragePooling1D()(inp)))
            model.save(d/'model.keras')
            prediction=model(np.zeros((1,1000,1)),training=False).numpy()
            np.savez(d/'v.npz',probabilities=np.tile(prediction,(773,1)),record_ids=np.array([str(i) for i in range(773)]))
            for n in ('v.json','RESULT.json','HISTORY.json'):study.save(d/n,{})
            res={'parameter_count':6,'checkpoints':{'macro_f1':dict(file='model.keras',validation_pred_file='v.npz',validation_pred_receipt_file='v.json',epoch=1,validation={'macro_f1':.4})}}
            with (patch.object(study,'ROOT',root),patch.object(study,'CACHE',cache),patch.object(study,'COHORT',cache/'COHORT.json'),
                  patch.object(common,'REFERENCE',cache),patch.dict(os.environ,{'ECG_EXPORT_ROOT':str(root)}),
                  patch.object(study,'directory',return_value=d),patch('worker.verify_result',return_value=res)):
                archive=export_results(study.roster(['mobilenet_width035','lstm_2x192']))
            import_results(archive,root/'received',cache)
            self.assertEqual(len(list((root/'received').glob('*/model.keras'))),14)
            with archive.open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):import_results(archive,root/'bad',cache)
            self.assertFalse((root/'bad').exists())
