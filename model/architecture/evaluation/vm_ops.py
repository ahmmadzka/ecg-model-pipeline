"""Manual post-training stages, always bound to the newly trained VM run."""
from common import *
import numpy as np
DATASETS=['ptbxl','sph','cpsc2018']

def validation(c,seed):
 from worker import verify_result
 d=directory(c,seed);r=verify_result(d);v=r['checkpoints']['macro_f1']
 report=dict(status='PASS',arm=c['id'],seed=seed,selected_epoch=v['epoch'],validation=v['validation'],validation_records=773,checkpoint_sha256=v['sha256'])
 save(d/'VALIDATION_REVIEW.json',report);print(json.dumps(report,indent=2));return report

def converted(c,seed):return directory(c,seed)/'TFLITE'/'model.tflite'

def convert(c,seed,guard):
 from worker import verify_result
 d=directory(c,seed);r=verify_result(d);v=r['checkpoints']['macro_f1'];dest=converted(c,seed)
 if dest.exists():
  seal=read(dest.with_suffix('.json'),{})
  if seal.get('status')!='PASS' or seal.get('model_sha256')!=sha(dest) or seal.get('checkpoint_sha256')!=v['sha256']:raise RuntimeError('Conversion seal mismatch')
  print('Already converted and sealed',dest);return
 from convert_tflite import run
 run(d/v['file'],dest,guard=guard)

def evaluate_tflite(c,seed,ds,guard):
 os.environ['CUDA_VISIBLE_DEVICES']='-1'
 import tensorflow as tf
 from data import dataset
 from pipeline import preprocess,windows
 from metrics import Metric
 from worker import verify_result
 d=directory(c,seed);result=verify_result(d);model=converted(c,seed);seal=read(model.with_suffix('.json'),{})
 if seal.get('status')!='PASS' or seal.get('model_sha256')!=sha(model) or seal.get('checkpoint_sha256')!=result['checkpoints']['macro_f1']['sha256']:raise RuntimeError('Convert and verify the selected VM checkpoint first')
 stem=d/('TFLITE_'+ds);receipt=read(stem.with_suffix('.json'));ident=json_hash(dict(model=sha(model),cohort=sha(COHORT),recipe=sha(CACHE/'TRAINING_RECIPE.json'),dataset=ds))
 if receipt:
  if receipt['identity']!=ident or sha(stem.with_suffix('.npz'))!=receipt['sha256']:raise RuntimeError('TFLite prediction seal mismatch')
  print('Already sealed',stem);return
 interpreter=tf.lite.Interpreter(model_path=str(model),num_threads=4);interpreter.allocate_tensors();it=interpreter.get_input_details()[0];ot=interpreter.get_output_details()[0]
 if list(it['shape'])!=[1,1000,1] or list(ot['shape'])!=[1,3]:raise RuntimeError('Fixed IO contract changed')
 x,rr=dataset(ds,'internal_test' if ds=='ptbxl' else None,'family');progressfile=d/('TFLITE_PROGRESS_'+ds+'.json');progress=read(progressfile,dict(identity=ident,cursor=0,probabilities=[]))
 if progress['identity']!=ident:raise RuntimeError('TFLite resume identity changed')
 out=progress['probabilities']
 if len(out)!=progress['cursor']:raise RuntimeError('TFLite progress cursor mismatch')
 for i in range(progress['cursor'],len(rr)):
  guard();rec=rr[i];ww=windows(x[rec['offset']:rec['offset']+rec['length'],0]);z=preprocess([w for _,w in ww],c);pp=[]
  for window in z:
   guard();interpreter.reset_all_variables();interpreter.set_tensor(it['index'],window.reshape(1,1000,1));interpreter.invoke();pp.append(interpreter.get_tensor(ot['index'])[0])
  out.append(np.asarray(pp).mean(0).tolist())
  if (i+1)%32==0 or i+1==len(rr):
   save(progressfile,dict(identity=ident,cursor=i+1,probabilities=out));save(ROOT/'CURRENT_WORK.json',dict(phase='TFLITE_EVALUATION',arm=c['id'],seed=seed,dataset=ds,completed=i+1,total=len(rr),time=time.time()))
 p=np.asarray(out);y=np.asarray([r['class_index'] for r in rr]);mask=np.asarray([r['primary'] for r in rr],dtype=bool)
 tmp=stem.with_suffix('.writing.npz');np.savez(tmp,probabilities=p,labels=y,primary=mask,record_ids=np.asarray([r['record_id'] for r in rr]),patient_ids=np.asarray([str(r['patient_id']) for r in rr]));os.replace(tmp,stem.with_suffix('.npz'))
 report=dict(status='SEALED',identity=ident,sha256=sha(stem.with_suffix('.npz')),model_sha256=sha(model),records=len(rr),primary=Metric(y[mask],p[mask]).full(),family_secondary=Metric(y,p).full(),class_order=CLASSES,threads=4)
 kerasfile=d/f'PRED_macro_f1_{ds}.npz'
 if kerasfile.exists():
  kseal=read(kerasfile.with_suffix('.json'),{})
  if kseal.get('sha256')!=sha(kerasfile):raise RuntimeError('Keras reference seal mismatch')
  with np.load(kerasfile,allow_pickle=False) as k:
   if not np.array_equal(k['record_ids'],[r['record_id'] for r in rr]):raise RuntimeError('Keras/TFLite record order differs')
   report['keras_comparison']=dict(maxabs=float(np.abs(p-k['probabilities']).max()),argmax_agreement=float((p.argmax(1)==k['probabilities'].argmax(1)).mean()),interpretation='descriptive target comparison; conversion acceptance uses validation only')
 save(stem.with_suffix('.json'),report);print('SEALED',stem)

def status():
 rows=[]
 for c in configs():
  for seed in SEEDS:
   d=directory(c,seed);r=read(d/'RESULT.json',{});rows.append(dict(model=c['architecture'],seed=seed,training=r.get('status','NOT_STARTED'),epochs=r.get('epochs'),keras=sum((d/f'PRED_macro_f1_{ds}.json').exists() for ds in DATASETS),converted=converted(c,seed).exists(),tflite=sum((d/f'TFLITE_{ds}.json').exists() for ds in DATASETS)))
 return dict(session=session,rows=rows,current_work=read(ROOT/'CURRENT_WORK.json'),resources=read(ROOT/'RESOURCE_STATUS.json'),pause=read(ROOT/'PAUSE_STATUS.json'),counts=dict(training=sum(r['training']=='COMPLETE' for r in rows),keras=sum(r['keras'] for r in rows),converted=sum(r['converted'] for r in rows),tflite=sum(r['tflite'] for r in rows)))

def verify_campaign():
 from worker import verify_result
 from data import dataset
 from metrics import Metric
 s=status();ledger=ROOT/'ADMISSION_LEDGER.jsonl';admissions=[json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []
 keys=[(r['config']['id'],r['seed']) for r in admissions]
 if len(keys)!=len(set(keys)) or len(keys)>15:raise RuntimeError('Duplicate or excess admission')
 for c in configs():
  for seed in SEEDS:
   d=directory(c,seed)
   if not (d/'RESULT.json').exists():continue
   r=verify_result(d)
   if r['configuration_hash']!=identity(c,seed):raise RuntimeError('VM configuration identity differs')
   if read(d/'INITIAL_STATE.json',{}).get('pretrained_weights_loaded') is not False:raise RuntimeError('Missing fresh initialization record')
   for ds in DATASETS:
    for stem in [d/f'PRED_macro_f1_{ds}',d/f'TFLITE_{ds}']:
     seal=read(stem.with_suffix('.json'))
     if seal:
      if sha(stem.with_suffix('.npz'))!=seal['sha256']:raise RuntimeError('Changed predictions '+str(stem))
      _,rr=dataset(ds,'internal_test' if ds=='ptbxl' else None,'family')
      with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
       if not np.array_equal(z['record_ids'].astype(str),[str(x['record_id']) for x in rr]) or not np.array_equal(z['labels'],[x['class_index'] for x in rr]) or not np.array_equal(z['primary'],[x['primary'] for x in rr]):raise RuntimeError('Prediction evaluator coverage changed')
       Metric(z['labels'],z['probabilities'])
   cp=converted(c,seed)
   if cp.exists():
    seal=read(cp.with_suffix('.json'),{})
    if seal.get('status')!='PASS' or seal.get('model_sha256')!=sha(cp) or seal.get('checkpoint_sha256')!=r['checkpoints']['macro_f1']['sha256']:raise RuntimeError('Changed TFLite model')
 expected=dict(training=15,keras=45,converted=15,tflite=45)
 bootstrap_receipts=[]
 for c in configs():
  for ds in DATASETS:
   b=read(ROOT/'BOOTSTRAP'/c['id']/ds/'RESULT.json',{})
   if b and (b.get('status')!='COMPLETE' or b.get('bootstrap',{}).get('B')!=10000 or b.get('n_seeds')!=5):raise RuntimeError('Bootstrap receipt incomplete or wrong replication/seed count')
   if b:
    replicates=ROOT/'BOOTSTRAP'/c['id']/ds/'replicates.npy'
    if np.load(replicates,mmap_mode='r').shape!=(10000,len(b['summary'])):raise RuntimeError('Actual bootstrap replication coverage differs')
    bootstrap_receipts.append(c['id']+'/'+ds)
 report=dict(status='COMPLETE' if s['counts']==expected and len(keys)==15 and len(bootstrap_receipts)==9 else 'PENDING',counts=s['counts'],expected=expected,admissions=len(keys),bootstrap_complete=len(bootstrap_receipts),bootstrap_expected=9,all_reported_artifacts_hashed=True)
 save(ROOT/'FINAL_VERIFICATION.json',report);return report

def inspect_model(c):
 os.environ['CUDA_VISIBLE_DEVICES']='-1'
 from tensorflow import keras
 keras.utils.set_random_seed(20261211)
 filename,fn={'ResNet18-1D':('resnet18_1d.py','build_resnet18'),'MobileNetV2-1D':('mobilenetv2_1d.py','build_mobilenetv2'),'LSTM2x64':('lstm_2x64.py','build_lstm')}[c['architecture']]
 model=getattr(module('inspect_'+filename[:-3],CODE/'pinned'/filename),fn)(input_shape=(None,1),num_classes=3,dropout=.2)
 model.summary();print(json.dumps(dict(architecture=c['architecture'],parameters=model.count_params(),input=str(model.input_shape),output=str(model.output_shape),random_initialization=True)))

def smoke_gpu(guard):
 from worker import gpu,build,optimizer,functions
 tf,keras=gpu();report=[]
 for c in configs():
  guard();model=build(tf,keras,900001,c);opt=optimizer(keras,model);step,infer=functions(tf,keras,model,opt,[1.,1.,1.])
  x=np.random.default_rng(900001).normal(size=(32,1000,1)).astype('float32');y=np.arange(32,dtype='int32')%3;loss=float(step(x,y));p=infer(x).numpy()
  if not np.isfinite(loss) or p.shape!=(32,3):raise RuntimeError('Synthetic GPU smoke failed')
  report.append(dict(architecture=c['architecture'],loss=loss,shape=list(p.shape),synthetic=True));keras.backend.clear_session()
 save(ROOT/'GPU_SMOKE.json',dict(status='PASS',research_admissions=0,models=report));print('PASS synthetic GPU smoke; no research admission')

def bootstrap(ds,guard):
 from metrics import analyze
 for c in configs():
  ps=[];ref=None
  for seed in SEEDS:
   path=directory(c,seed)/f'PRED_macro_f1_{ds}.npz';seal=read(path.with_suffix('.json'),{})
   if seal.get('sha256')!=sha(path):raise RuntimeError('All five sealed Keras evaluations required')
   with np.load(path,allow_pickle=False) as z:
    mask=z['primary'].astype(bool);ids=z['record_ids'][mask];y=z['labels'][mask];patients=z['patient_ids'][mask]
    if ref is not None and not np.array_equal(ref,ids):raise RuntimeError('Seed coverage differs')
    ref=ids;ps.append(z['probabilities'][mask])
  analyze(c['id']+'_'+ds,y,ps,patients,ROOT/'BOOTSTRAP'/c['id']/ds,guard,B=10000,workers=2)
