"""Portable, inference-only handoff. No optimizer, pickle or raw ECG in exports."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import zipfile

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()

def export_results(jobs):
    from study import BASE,ROOT,CACHE,MAIN,COHORT,CLASSES,directory,legacy_path,read,sha
    from worker import verify_result
    folder=Path(os.environ['ECG_EXPORT_ROOT'])
    folder.mkdir(parents=True,exist_ok=True)
    archive=folder/'ecg-architecture.zip'
    paths={}
    summary=[]
    for name,seed in jobs:
        reused=read(ROOT/f'REUSED_{seed}.json') if name==BASE else None
        if reused:
            d=legacy_path(seed)
            if not d or str(d)!=reused['path'] or sha(d/'RESULT.json')!=reused['sha256']:
                raise ValueError('Baseline changed')
            result=read(d/'RESULT.json')
        else:
            d=directory(name,seed)
            result=verify_result(d)
        cp=result['checkpoints']['macro_f1']
        prefix=f'{name}_s{seed}'
        for file in [cp['file'],'RESULT.json','HISTORY.json',cp['validation_pred_file'],cp['validation_pred_receipt_file']]:
            paths[f'{prefix}/{file}']=d/file
        summary.append(dict(folder=prefix,name=name,seed=seed,epoch=cp['epoch'],parameters=result['parameter_count'],
                            val_f1=cp['validation']['macro_f1'],reused=bool(reused),checkpoint=cp['file'],
                            validation=cp['validation_pred_file']))
    for name in ['ACCEPTANCE.json','RUNTIME_ENVIRONMENT.json','ADMISSION_LEDGER.jsonl','FINALISTS.json']:
        paths['protocol/'+name]=ROOT/name
    paths['protocol/architecture_study.json']=MAIN/'configs/architecture_study.json'
    paths['protocol/SOURCE_MANIFEST.json']=MAIN/'SOURCE_MANIFEST.json'
    paths['protocol/cache_manifest.json']=CACHE/'MANIFEST.json'
    from common import REFERENCE
    paths['protocol/reference_manifest.json']=REFERENCE/'REFERENCE_MANIFEST.json'
    paths['protocol/cache_verification.json']=CACHE/'PREPROCESS_VERIFIED.json'
    manifest=dict(format='ecg-architecture-v1',models=summary,cohort=sha(COHORT),class_order=CLASSES,
                  statistics=read(CACHE/'TRAINING_RECIPE.json')['statistics'],aggregation='mean_window_softmax',
                  samples=1000,hz=100,units='mV',lead='I',files={k:digest(v) for k,v in paths.items()})
    tmp=archive.with_suffix('.writing')
    with zipfile.ZipFile(tmp,'w') as z:
        for name,p in paths.items(): z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    os.replace(tmp,archive)
    side=archive.with_suffix('.zip.sha256')
    temp=side.with_suffix('.writing')
    temp.write_text(digest(archive)+'  '+archive.name+'\n')
    os.replace(temp,side)
    return archive

def import_results(archive,dest,cache):
    import numpy as np
    import tensorflow as tf
    tf.config.experimental.enable_tensor_float_32_execution(False)
    from training.engine.pinned.signal_operations import normalize
    if dest.exists(): raise FileExistsError(dest)
    if digest(archive)!=Path(str(archive)+'.sha256').read_text().split()[0]: raise ValueError('Archive checksum mismatch')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        with zipfile.ZipFile(archive) as z:
            m=json.loads(z.read('MANIFEST.json'))
            if m['format']!='ecg-architecture-v1' or len(m['models'])!=14 or digest(cache/'COHORT.json')!=m['cohort']:
                raise ValueError('Wrong architecture release or evaluator')
            if sorted(z.namelist())!=sorted([*m['files'],'MANIFEST.json']):raise ValueError('Archive inventory mismatch')
            for name,expected in m['files'].items():
                p=(tmp/name).resolve()
                if not p.is_relative_to(tmp.resolve()):raise ValueError('Invalid archive path')
                p.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,p.open('xb') as out: shutil.copyfileobj(src,out)
                if digest(p)!=expected:raise ValueError('File mismatch: '+name)
            (tmp/'MANIFEST.json').write_bytes(z.read('MANIFEST.json'))
        manifest_name='reference_manifest.json' if (cache/'REFERENCE_MANIFEST.json').exists() else 'cache_manifest.json'
        for key,h in json.loads((tmp/'protocol'/manifest_name).read_text()).items():
            if digest(cache/key)!=h:raise ValueError('Local evaluator mismatch: '+key)
        records=[r for r in json.loads((cache/'COHORT.json').read_text()) if r['dataset']=='ptbxl' and r['split']=='validation' and r['primary']]
        physical=np.load(cache/'physical.npy',mmap_mode='r')
        x=np.asarray([normalize(physical[r['offset']:r['offset']+1000,0],'source_standardization',m['statistics'])[0] for r in records],dtype='float32').reshape(773,1000,1)
        for item in m['models']:
            prefix=item['folder']
            if any(f"{prefix}/{item[k]}" not in m['files'] for k in ('checkpoint','validation')):
                raise ValueError('Model file missing from archive inventory')
            d=tmp/prefix
            model=tf.keras.models.load_model(d/item['checkpoint'],compile=False)
            with np.load(d/item['validation'],allow_pickle=False) as ref:
                np.testing.assert_array_equal(ref['record_ids'],[str(r['record_id']) for r in records])
                np.testing.assert_allclose(model.predict(x,batch_size=32,verbose=0),ref['probabilities'],rtol=1e-4,atol=1e-4)
            tf.keras.backend.clear_session()
        tmp.rename(dest)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Verify transferred models against local rebuilt validation cache')
    for key in ['archive','destination','cache']:parser.add_argument(key,type=Path)
    a=parser.parse_args()
    import_results(a.archive,a.destination,a.cache)
    print('PASS 14 models verified on 773 validation records')
