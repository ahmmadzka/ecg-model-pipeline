"""Sequential architecture study. The controller owns the shared lock across jobs."""
import os
import sys
from pathlib import Path
os.environ['ECG_SESSION'] = 'eksplorasi-arsitektur'
sys.path[:0] = [str(Path(__file__).resolve().parent / p) for p in ('training/engine','conversion')]
import subprocess
import time
from common import (ARCH_STUDY, CACHE, CLASSES, COHORT, MAIN, ROOT, canonical, directory,
                    json_hash, read, save, sha, verify)
from main import environment, project_lock
from safety import Guard, SafePause

MODELS = ARCH_STUDY['models']
FIRST = ARCH_STUDY['screen_seed']
EXTRA = ARCH_STUDY['repeat_seeds']
BASE = 'RESNET18_1D'
LEGACY = '17d8b69b4414a357cd345470d8c126019cba77f5aaf8931e4ed257eff0ae7cab'

def lock_value(name, value):
    path = ROOT/name
    if path.exists() and read(path) != value:
        raise RuntimeError('Frozen record changed: '+name)
    save(path,value)

def fingerprint():
    expected={'COHORT.json':'b2b0b6cfbdcb1979469026be8f433ba50af5cfc240c69f2eb4b3ba829cb5f0a3',
              'TRAINING_RECIPE.json':'7058aee2b66c26a08a9ca2ac1783208e6d8e7b0559c054b3896720b764c39dbe'}
    for file,h in expected.items():
        if sha(CACHE/file)!=h:raise ValueError('Wrong study input: '+file)
    prep=read(CACHE/'PREPROCESS_VERIFIED.json',{})
    reference_hash='940ad2cee2387d2ef7a05c4b967e53933cf4280cbe665a22f1614ef3e612d12a'
    reference_fingerprint=json_hash(dict(cohort=expected['COHORT.json'],recipe=expected['TRAINING_RECIPE.json'],
                                        reference=reference_hash,implementation='raw100_vm_v1_integer_ratio'))
    if prep.get('fingerprint')!=reference_fingerprint or prep.get('status')!='PASS':
        raise ValueError('Cache rebuild does not match frozen reference')
    env = environment(True)
    if not env['image'].startswith('sha256:'):
        raise ValueError('Load immutable image lock')
    return dict(runtime=env,code=sha(MAIN/'SOURCE_MANIFEST.json'),cohort=sha(COHORT),
                recipe=sha(CACHE/'TRAINING_RECIPE.json'),cache=sha(CACHE/'MANIFEST.json'))

def finalists(results):
    def key(name):
        metrics=results[name]['checkpoints']['macro_f1']['validation']
        return (-metrics['macro_f1'],metrics['CE'],results[name]['parameter_count'],name)
    return [min((n for n in MODELS if MODELS[n]['family']==family),key=key)
            for family in ('mobilenet','lstm')]

def roster(chosen):
    return ([(n,FIRST) for n in MODELS] + [(n,s) for s in EXTRA for n in chosen]
            + [(BASE,s) for s in [FIRST,*EXTRA]])

def legacy_path(seed):
    source=os.environ.get('ECG_BASELINE_SESSION','')
    if not source:
        matches=sorted(p.parent.name for p in ROOT.parent.glob('*/PRELAUNCH.json')
                       if read(p).get('protocol')=='VM_REPRODUCTION_V1'
                       and (p.parent/'runs'/directory(BASE,seed).name/'RESULT.json').is_file())
        if not matches: return None
        if len(matches)>1: raise ValueError('Set ECG_BASELINE_SESSION to choose among VM baselines')
        source=matches[0]
    if Path(source).name!=source or source in ('.','..',ROOT.name):
        raise ValueError('Invalid baseline session')
    root=ROOT.parent/source
    d=root/'runs'/directory(BASE,seed).name
    if not (d/'RESULT.json').exists():
        return None
    env=read(root/'RUNTIME_ENVIRONMENT.json',{})
    actual=read(ROOT/'RUNTIME_ENVIRONMENT.json')
    if (env.get('gpu','').split(',')[:2]!=actual['gpu'].split(',')[:2]
        or not env.get('image','').startswith('sha256:') or env.get('packages')!=actual['packages']
        or read(root/'PRELAUNCH.json',{}).get('protocol')!='VM_REPRODUCTION_V1'):
        raise ValueError('Baseline provenance mismatch')
    expected=json_hash(dict(campaign='VM_REPRODUCTION_V1',config=canonical(BASE),seed=seed,
                       cohort=sha(COHORT),recipe=sha(CACHE/'TRAINING_RECIPE.json'),code_manifest=LEGACY))
    from worker import verify_result
    result=verify_result(d,expected)
    if result['seed']!=seed or result['config']!=canonical(BASE):
        raise ValueError('Incorrect baseline run')
    return d

def run_job(name,seed):
    from worker import verify_result
    if (ROOT/'PAUSE_REQUEST').exists(): raise SafePause('Operator paused queue')
    d=directory(name,seed)
    if (d/'RESULT.json').exists():
        return verify_result(d)
    if name==BASE and not (d/'STARTED.json').exists():
        legacy=legacy_path(seed)
        if legacy:
            lock_value(f'REUSED_{seed}.json',dict(path=str(legacy),sha256=sha(legacy/'RESULT.json')))
            return read(legacy/'RESULT.json')
    if (ROOT/f'REUSED_{seed}.json').exists() and name==BASE:
        raise RuntimeError('Previously selected baseline unavailable')
    log=ROOT/'logs'/f'{name}_{seed}.log'
    log.parent.mkdir(exist_ok=True)
    while True:
        save(ROOT/'QUEUE.json',dict(status='TRAINING',model=name,seed=seed,log=str(log),time=time.time()))
        with log.open('a') as out:
            rc=subprocess.call([sys.executable,'-u',__file__,'job',name,str(seed)],stdout=out,stderr=subprocess.STDOUT)
        if rc==0:
            return verify_result(d)
        if rc!=75:
            raise RuntimeError(f'Worker exit {rc}. See {log}')
        pause=read(ROOT/'PAUSE_STATUS.json',{})
        reason=pause.get('reason','')
        if (ROOT/'PAUSE_REQUEST').exists() or not reason or '85C' in reason or 'Signal' in reason or pause.get('checkpoint_error'):
            raise SafePause(reason or 'Manual intervention required')
        guard=Guard(stage='train')
        try:
            while not (ROOT/'PAUSE_REQUEST').exists():
                try:
                    guard.resume_check(automatic=True)
                    break
                except SafePause as exc:
                    if '85C' in str(exc): raise
                    time.sleep(5)
            if (ROOT/'PAUSE_REQUEST').exists(): raise SafePause('Operator paused queue')
        finally: guard.close()

def controller():
    from study_archive import export_results
    with project_lock(ROOT.parent/'.heavy-stage.lock'):
        verify()
        seal=fingerprint()
        if (ROOT/'PAUSE_REQUEST').exists(): raise SafePause('Operator paused queue')
        if read(ROOT/'ACCEPTANCE.json')!=seal:
            raise ValueError('Run preflight for this image and cache')
        lock_value('RUNTIME_ENVIRONMENT.json',seal['runtime'])
        lock_value('PRELAUNCH.json',dict(status='READY',protocol='architecture_study',maximum=14))
        results={name:run_job(name,FIRST) for name in MODELS}
        selected=finalists(results)
        lock_value('FINALISTS.json',selected)
        for name,seed in roster(selected)[len(MODELS):]:
            run_job(name,seed)
        archive=export_results(roster(selected))
        save(ROOT/'QUEUE.json',dict(status='COMPLETE',models=14,archive=str(archive)))

def smoke(name,checkpoint):
    import numpy as np
    from worker import gpu,build,optimizer,functions
    guard=Guard(stage='train')
    try:
        guard.preflight()
        tf,keras=gpu()
        c=canonical(name)
        model=build(tf,keras,FIRST,c)
        assert model.count_params()==MODELS.get(name,{'parameters':3855043})['parameters']
        step,_=functions(tf,keras,model,optimizer(keras,model),[1.,1.,1.])
        value=step(np.zeros((32,1000,1),np.float32),np.arange(32,dtype=np.int32)%3)
        if not np.isfinite(float(value)):raise ValueError('Synthetic loss is not finite')
        model.save(checkpoint)
        guard(force=True)
    finally: guard.close()

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    cmd=sys.argv[1]
    if cmd=='queue':
        controller()
    elif cmd=='preflight':
        with project_lock(ROOT.parent/'.heavy-stage.lock'):
            verify()
            seal=fingerprint()
            for name in dict.fromkeys(['lstm_2x560','lstm_3x432',*MODELS,BASE]):
                import tempfile
                with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                    cp=str(Path(tmp)/'synthetic.keras')
                    subprocess.run([sys.executable,__file__,'smoke',name,cp],check=True)
                    subprocess.run([sys.executable,__file__,'smoke-convert',cp],check=True)
            lock_value('ACCEPTANCE.json',seal)
    elif cmd=='smoke': smoke(sys.argv[2],sys.argv[3])
    elif cmd=='smoke-convert':
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        import numpy as np
        base=tf.keras.models.load_model(sys.argv[2],compile=False)
        cfg=base.get_config()
        cfg['layers'][0]['config']['batch_shape']=[1,1000,1]
        fixed=tf.keras.Model.from_config(cfg)
        fixed.set_weights(base.get_weights())
        converter=tf.lite.TFLiteConverter.from_keras_model(fixed)
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        engine=tf.lite.Interpreter(model_content=converter.convert(),num_threads=1)
        engine.allocate_tensors()
        x=np.zeros((1,1000,1),np.float32)
        engine.set_tensor(engine.get_input_details()[0]['index'],x)
        engine.invoke()
        np.testing.assert_allclose(engine.get_tensor(engine.get_output_details()[0]['index']),base(x,training=False),atol=.005)
    elif cmd=='job':
        from worker import train
        guard=Guard(stage='train')
        try:
            guard.preflight()
            train(canonical(sys.argv[2]),int(sys.argv[3]),guard)
        finally: guard.close()
    elif cmd=='export':
        from study_archive import export_results
        with project_lock(ROOT.parent/'.heavy-stage.lock'):
            print(export_results(roster(read(ROOT/'FINALISTS.json'))))
    elif cmd=='resume-check':
        with project_lock(ROOT.parent/'.heavy-stage.lock'):
            guard=Guard(stage='train')
            try: guard.resume_check()
            finally: guard.close()
    else: raise ValueError('Unknown command '+cmd)

if __name__=='__main__':
    try: main()
    except SafePause as exc:
        if sys.argv[1]=='queue':save(ROOT/'QUEUE.json',dict(status='PAUSED',reason=str(exc),time=time.time()))
        print(exc,file=sys.stderr)
        sys.exit(75)
    except Exception as exc:
        if sys.argv[1]=='queue':
            save(ROOT/'QUEUE.json',dict(status='STOPPED',reason=str(exc),time=time.time()))
        raise
