"""Linux workers for the local ECG campaign. Process isolation releases device memory."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time
import zipfile

MAIN = Path(__file__).resolve().parent
sys.path[:0] = [str(MAIN / p) for p in ('training/engine', 'cohort', 'preprocessing')]
from common import ARCH_STUDY, CACHE, CLASSES, COHORT, REFERENCE, ROOT, canonical, directory, read, save, sha, verify
from safety import Guard, SafePause

PROFILE = 'd23_window1000_mean_softmax_v1'
NORMALIZATION = 'source_train_mean_population_sd'
EXPECTED = {'COHORT.json':'b2b0b6cfbdcb1979469026be8f433ba50af5cfc240c69f2eb4b3ba829cb5f0a3',
            'TRAINING_RECIPE.json':'7058aee2b66c26a08a9ca2ac1783208e6d8e7b0559c054b3896720b764c39dbe',
            'INDEX.json':'153436ed81c1d91b49b6b72727d283f420e08cfd523d579de24f442f7695a46e',
            'physical.npy':'940ad2cee2387d2ef7a05c4b967e53933cf4280cbe665a22f1614ef3e612d12a'}

class LaptopGuard(Guard):
    def __init__(self, lane):
        super().__init__('train' if lane=='gpu' else lane, output_root=ROOT/lane, disk_root=ROOT)
        self.lane=lane
        self.profile.update(disk_free_fraction_min=0, disk_free_gib_min=10)

    def _sample(self):
        sample=read(ROOT/'HOST.json',{})
        if time.time()-sample.get('time',0)>35:
            raise RuntimeError('Stale host telemetry')
        import shutil
        usage=shutil.disk_usage(ROOT)
        return dict(sample, disk_total_bytes=usage.total, disk_free_bytes=usage.free)

    def _reason(self, sample, preflight=False, resuming=False):
        if not sample.get('AC_connected'):
            return 'Connect the laptop charger'
        if self.gpu_required and sample.get('gpu_temp_C',0)>=85:
            return 'GPU temperature >=85C: safe stop'
        if sample['host_memory_available_bytes']<4*1024**3:
            return 'Windows available RAM below 4 GiB'
        if sample['project_RAM_bytes']>=9_000_000_000:
            return 'Project RAM at 9 GB'
        if (ROOT/self.lane/'YIELD_REQUEST').exists():
            return 'Yield CPU work to training'
        self.profile['host_available_fraction_min']=0
        self.profile['gpu_global_used_fraction_pause']=1.01
        return super()._reason(sample, preflight=False, resuming=resuming)

def package(folder, target, files):
    temp=target.with_suffix('.writing')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in files:
            z.write(folder/name,name)
    os.replace(temp,target)

def dataset_packages(guard):
    import hashlib
    import numpy as np
    from pinned.signal_operations import normalize
    root=ROOT/'datasets'
    reference=read(CACHE/'TRAINING_RECIPE.json')
    stats=reference['statistics']
    save(root/'statistics.json',stats)
    pipeline=dict(profile=PROFILE,lead='I',rate=100,normalization=NORMALIZATION,
                  window=1000,stride=1000,tail='end_aligned',aggregate='mean_softmax',classes=CLASSES,
                  statistics_sha256=sha(root/'statistics.json'))
    save(root/'pipeline.json',pipeline)
    physical=np.load(CACHE/'physical.npy',mmap_mode='r')
    cohort=read(COHORT)
    groups={'validation':[r for r in cohort if r['dataset']=='ptbxl' and r['split']=='validation' and r['primary']]}
    for dataset in ARCH_STUDY['coverage']:
        groups[dataset]=[r for r in cohort if r['dataset']==dataset and r['primary'] and (dataset!='ptbxl' or r['split']=='internal_test')]
    groups['fixture']=groups['validation'][:3]
    for name,rows in groups.items():
        assert len(rows)==({'validation':773,'fixture':3}|ARCH_STUDY['coverage'])[name]
        folder=root/name
        folder.mkdir(parents=True,exist_ok=True)
        old=read(folder/'PACKAGE.json')
        if old:
            assert old['zip']==sha(folder/'dataset.zip') and old['cohort']==sha(COHORT)
            continue
        n=sum(r['length'] for r in rows)
        x=np.lib.format.open_memmap(folder/'samples.npy',mode='w+',dtype='<f4',shape=(n,1))
        with (folder/'labels.csv').open('w',newline='') as lf, (folder/'records.csv').open('w',newline='') as rf:
            labels,records=csv.writer(lf),csv.writer(rf)
            labels.writerow(['record_id','label_index','label_name'])
            records.writerow(['record_id','offset','length'])
            cursor=0
            for row in rows:
                guard()
                start,length=row['offset'],row['length']
                x[cursor:cursor+length,0]=normalize(physical[start:start+length,0],'source_standardization',stats)[0]
                labels.writerow([row['record_id'],row['class_index'],CLASSES[row['class_index']]])
                records.writerow([row['record_id'],cursor,length])
                cursor+=length
        x.flush()
        del x
        files=['samples.npy','labels.csv','records.csv']
        checksum=hashlib.sha256()
        for filename in files:
            p=folder/filename
            checksum.update(p.stat().st_size.to_bytes(8,'big'))
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(1048576),b''):
                    checksum.update(chunk)
        meta=dict(package_version=2,dataset_id='d23_local1122_'+name,class_labels_ordered=CLASSES,
                  input_shape_per_sample=[-1,1],n_samples=len(rows),total_points=n,sampling_rate_hz=100,
                  lead='I',duration_policy='full_record',normalization=NORMALIZATION,fixture=name=='fixture',
                  pipeline_sha256=sha(root/'pipeline.json'),statistics_sha256=pipeline['statistics_sha256'],
                  sha256=checksum.hexdigest(),inference_profile=PROFILE,source_only_normalization=True,primary=name not in ('validation','fixture'))
        save(folder/'dataset_metadata.json',meta)
        package(folder,folder/'dataset.zip',files+['dataset_metadata.json'])
        save(folder/'PACKAGE.json',dict(zip=sha(folder/'dataset.zip'),cohort=sha(COHORT),records=len(rows)))

def prepare(guard):
    from build_cohort import run as cohort_run
    from preprocess import run as preprocess_run
    verify(require_data=False)
    if read(REFERENCE/'REFERENCE_MANIFEST.json')!=EXPECTED:
        raise RuntimeError('Unexpected frozen input manifest')
    for name,h in EXPECTED.items():
        if sha(REFERENCE/name)!=h:
            raise RuntimeError('Frozen file checksum mismatch '+name)
    if not (CACHE/'READY.json').exists():
        if not (CACHE/'COHORT_QA.json').exists():
            cohort_run(guard=guard)
        preprocess_run(True,guard=guard)
    verify()
    for name in ('COHORT.json','TRAINING_RECIPE.json','INDEX.json'):
        if sha(CACHE/name)!=EXPECTED[name]:
            raise RuntimeError('Rebuilt metadata differs '+name)
    dataset_packages(guard)
    save(ROOT/'INPUTS.json',dict(status='PASS',cohort=sha(COHORT),cache=sha(CACHE/'MANIFEST.json')))

def cpu_tf():
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    return tf

def convert(guard, checkpoint, folder, model_id, architecture, seed, validation=None):
    import numpy as np
    tf=cpu_tf()
    folder.mkdir(parents=True,exist_ok=True)
    ready=read(folder/'ACCEPTED.json')
    if ready:
        assert ready['checkpoint_sha256']==sha(checkpoint) and ready['sha256']==sha(folder/'model.tflite') and ready['zip']==sha(folder/'model.zip')
        return
    base=tf.keras.models.load_model(checkpoint,compile=False)
    config=base.get_config()
    config['layers'][0]['config']['batch_shape']=[1,1000,1]
    model=tf.keras.Model.from_config(config)
    model.set_weights(base.get_weights())
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    blob=converter.convert()
    engine=tf.lite.Interpreter(model_content=blob,num_threads=2)
    engine.allocate_tensors()
    inp,out=engine.get_input_details()[0],engine.get_output_details()[0]
    assert list(inp['shape'])==[1,1000,1] and list(out['shape'])==[1,3] and inp['dtype']==out['dtype']==np.float32
    def invoke(x):
        engine.reset_all_variables()
        engine.set_tensor(inp['index'],np.asarray(x,dtype='float32').reshape(1,1000,1))
        engine.invoke()
        result=engine.get_tensor(out['index'])[0]
        assert np.isfinite(result).all() and abs(float(result.sum())-1)<1e-5
        return result
    x=np.zeros(1000)
    a=invoke(x)
    invoke(np.ones(1000))
    np.testing.assert_allclose(a,invoke(x),atol=1e-6,rtol=0)
    np.testing.assert_allclose(a,base(x.astype('float32').reshape(1,1000,1),training=False).numpy()[0],atol=.005,rtol=0)
    parity={}
    if validation:
        inputs=np.load(ROOT/'datasets/validation/samples.npy',mmap_mode='r').reshape(773,1000,1)
        with np.load(validation,allow_pickle=False) as ref:
            ids=ref['record_ids'].astype(str)
            truth=ref['probabilities']
        with (ROOT/'datasets/validation/records.csv').open(newline='') as f:
            assert list(ids)==[r['record_id'] for r in csv.DictReader(f)]
        preds=[]
        for row in inputs:
            guard()
            preds.append(invoke(row))
        preds=np.asarray(preds)
        delta=float(np.max(np.abs(preds-truth)))
        agreement=float(np.mean(preds.argmax(1)==truth.argmax(1)))
        parity=dict(maxabs=delta,agreement=agreement,validation_records=773)
        save(folder/'PARITY.json',parity)
        assert delta<=.005 and agreement>=.995, parity
    model_file=folder/'model.tflite'
    temp=model_file.with_suffix('.writing')
    temp.write_bytes(blob)
    os.replace(temp,model_file)
    pipeline=ROOT/'datasets/pipeline.json'
    meta=dict(package_version=1,model_id=model_id,architecture=architecture,seed=seed,
              class_labels_ordered=CLASSES,input_shape=[1,1000,1],output_shape=[1,3],
              input_dtype='float32',quantization='float32',quantization_params_if_int8=None,
              sha256=sha(model_file),inference_profile=PROFILE,source_checkpoint_sha256=sha(checkpoint),
              preprocessing_required=dict(lead='I',sampling_rate_hz=100,segment_seconds=10,
              normalization=NORMALIZATION,pipeline_sha256=sha(pipeline),statistics_sha256=sha(ROOT/'datasets/statistics.json')))
    save(folder/'model_metadata.json',meta)
    package(folder,folder/'model.zip',['model.tflite','model_metadata.json'])
    save(folder/'ACCEPTED.json',dict(status='PASS',**parity,sha256=meta['sha256'],
         checkpoint_sha256=meta['source_checkpoint_sha256'],zip=sha(folder/'model.zip')))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','smoke','fixture','train','convert','evaluate','audit','report'])
    p.add_argument('model',nargs='?')
    p.add_argument('seed',type=int,nargs='?')
    a=p.parse_args()
    lane='gpu' if a.action in ('smoke','train') else 'cpu'
    guard=LaptopGuard(lane)
    try:
        guard.preflight()
        if a.action=='prepare':
            prepare(guard)
            return
        verify()
        if a.action=='report':
            from local_report import run
            run(guard)
            return
        from worker import build, evaluate, functions, gpu, optimizer, train, verify_result
        if a.action=='audit':
            import numpy as np
            from metrics import Metric
            for name in ARCH_STUDY['models']:
                for seed in ARCH_STUDY['seeds']:
                    d=directory(name,seed)
                    verify_result(d)
                    for ds,n in ARCH_STUDY['coverage'].items():
                        path=d/f'PRED_macro_f1_{ds}.npz'
                        seal=read(path.with_suffix('.json'))
                        assert seal['sha256']==sha(path)
                        with np.load(path,allow_pickle=False) as z:
                            mask=z['primary']
                            assert int(mask.sum())==n
                            Metric(z['labels'][mask],z['probabilities'][mask])
            save(ROOT/'KERAS_AUDIT.json',dict(status='PASS',runs=30,datasets=90))
            return
        c=canonical(a.model)
        seed=a.seed or ARCH_STUDY['seeds'][0]
        if a.action=='smoke':
            import numpy as np
            tf,keras=gpu()
            model=build(tf,keras,seed,c)
            assert model.count_params()==c['parameters']
            shape=(32,1000,1)
            step,infer=functions(tf,keras,model,optimizer(keras,model),[1.,1.,1.])
            x=np.random.default_rng(4).normal(0,.2,shape).astype('float32')
            step(x,np.arange(32,dtype='int32')%3)
            guard()
            reference=infer(x[:2]).numpy()
            target=ROOT/'smoke'/a.model
            target.mkdir(parents=True,exist_ok=True)
            model.save(target/'model.keras')
            loaded=keras.models.load_model(target/'model.keras',compile=False)
            np.testing.assert_allclose(loaded(x[:2],training=False).numpy(),reference,atol=1e-5)
            save(target/'GPU.json',dict(status='PASS',parameters=c['parameters'],batch=32,dtype='float32',
                 peak_MiB=tf.config.experimental.get_memory_info('GPU:0')['peak']/2**20))
        elif a.action=='fixture':
            folder=ROOT/'smoke'/a.model
            convert(guard,folder/'model.keras',folder,'d23_local1122_fixture_'+a.model,a.model,seed)
        elif a.action=='train':
            train(c,seed,guard)
        elif a.action=='evaluate':
            evaluate(c,seed,guard,cpu=True,work_file=ROOT/'CPU_WORK.json')
        else:
            d=directory(c,seed)
            result=verify_result(d)
            cp=result['checkpoints']['macro_f1']
            convert(guard,d/cp['file'],d/'tflite',f'd23_local1122_{a.model}_s{seed}',a.model,seed,d/cp['validation_pred_file'])
    finally:
        guard.close()

if __name__=='__main__':
    try:
        main()
    except SafePause as exc:
        print(exc,file=sys.stderr)
        sys.exit(75)
