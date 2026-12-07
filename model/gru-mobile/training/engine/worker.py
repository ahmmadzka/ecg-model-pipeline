"""One deterministic final-model GPU job or CPU analysis process. Source training only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2',TF_DETERMINISTIC_OPS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
from common import *
import argparse,gc
import numpy as np
from safety import Guard
RULES=['macro_f1']

def restore_exported_model_variables(model,numeric_arrays):
 """Recover .keras seed state from Store's m0..mN numeric arrays; return its hash.

 All learned and non-RNG variables must already match the exported archive.
 Keras can recreate seed generators on load, so only their two-integer state
 may differ before assignment. The input may be an np.load archive or mapping.
 """
 keys=numeric_arrays.files if hasattr(numeric_arrays,'files') else numeric_arrays.keys()
 if {k for k in keys if k.startswith('m')}!={'m'+str(i) for i in range(len(model.variables))}:raise RuntimeError('Exported model variable count mismatch')
 for i,v in enumerate(model.variables):
  expected=numeric_arrays['m'+str(i)];actual=v.numpy()
  if actual.shape!=expected.shape or actual.dtype!=expected.dtype:raise RuntimeError('Exported model variable shape/dtype mismatch')
  if not np.array_equal(actual,expected):
   name=str(getattr(v,'path',v.name))
   if 'seed_generator' not in name or expected.shape!=(2,) or expected.dtype.kind not in 'iu':raise RuntimeError('Exported learned weight differs from durable selected state: '+name)
  v.assign(expected)
 h=hashlib.sha256()
 for v in model.variables:h.update(v.numpy().tobytes())
 return h.hexdigest()

def load_selected_model(keras,d,checkpoint):
 """Keras supplies architecture/weights; durable numeric state also restores dropout RNG."""
 ptr=checkpoint['pointer'];arrays=d/ptr['arrays'];path=d/checkpoint['file']
 if sha(path)!=checkpoint['sha256'] or sha(arrays)!=ptr['arrays_sha256']:raise RuntimeError('Selected checkpoint checksum changed')
 model=keras.models.load_model(path,compile=False)
 with np.load(arrays,allow_pickle=False) as data:actual_hash=restore_exported_model_variables(model,data)
 if actual_hash!=checkpoint['numeric_state_hash'] or ptr['model_hash']!=checkpoint['numeric_state_hash']:raise RuntimeError('Selected numeric model identity mismatch')
 return model

def write_validation_prediction(d,epoch,y,p,records,model_hash):
 """Persist deterministic validation; an uncommitted epoch is never promoted."""
 p=np.asarray(p);y=np.asarray(y,dtype='int64')
 from metrics import Metric
 Metric(y,p)
 ids=np.asarray([str(r['record_id']) for r in records]);patients=np.asarray([str(r['patient_id']) for r in records])
 if len(y)!=773 or len(records)!=773 or len(set(ids))!=773:raise RuntimeError('Validation cohort coverage')
 folder=d/'VALIDATION';folder.mkdir(exist_ok=True);dest=folder/f'epoch_{epoch:02d}.npz';seal=dest.with_suffix('.json');cohort_hash=sha(COHORT)
 expected=dict(status='SEALED',epoch=epoch,model_hash=model_hash,cohort_sha256=cohort_hash,records=len(y),file=str(dest.relative_to(d)))
 if dest.exists():
  with np.load(dest,allow_pickle=False) as z:
   for name,value in [('probabilities',p),('labels',y),('record_ids',ids),('patient_ids',patients),('epoch',np.asarray(epoch)),('model_hash',np.asarray(model_hash)),('cohort_sha256',np.asarray(cohort_hash))]:
    if not np.array_equal(z[name],value):raise RuntimeError('Uncommitted validation epoch differs '+str(epoch))
 else:
  tmp=dest.with_suffix('.writing.npz');np.savez(tmp,probabilities=p,labels=y,record_ids=ids,patient_ids=patients,epoch=np.asarray(epoch),model_hash=np.asarray(model_hash),cohort_sha256=np.asarray(cohort_hash));os.replace(tmp,dest)
 expected['sha256']=sha(dest);old=read(seal)
 if old is not None and old!=expected:raise RuntimeError('Validation prediction seal changed')
 if old is None:save(seal,expected)
 return expected

def verify_validation_prediction(d,receipt):
 p=d/receipt['file'];seal=read(p.with_suffix('.json'))
 if not seal or seal!=receipt or receipt.get('status')!='SEALED' or sha(p)!=receipt['sha256'] or receipt['cohort_sha256']!=sha(COHORT):raise RuntimeError('Validation prediction seal mismatch')
 with np.load(p,allow_pickle=False) as z:
  if int(z['epoch'])!=receipt['epoch'] or str(z['model_hash'])!=receipt['model_hash'] or str(z['cohort_sha256'])!=receipt['cohort_sha256'] or len(z['labels'])!=773 or len(set(z['record_ids'].tolist()))!=773:raise RuntimeError('Validation metadata mismatch')
  from metrics import Metric
  Metric(z['labels'],z['probabilities'])
 return receipt

def verify_validation_history(d,state):
 for h in state['history']:
  receipt=h.get('validation_prediction')
  if not receipt or receipt['epoch']!=h['epoch'] or receipt['model_hash']!=h['model_hash']:raise RuntimeError('Missing committed validation epoch')
  verify_validation_prediction(d,receipt)

def selector_states(rules):
 import copy
 return copy.deepcopy({k:dict(best=r.best,reference=str(r.reference) if r.reference is not None else None,stale=r.stale,history=r.history) for k,r in rules.items()})

def seal_prediction_metrics(d,result):
 """Recover metric files only from the sealed primary-checkpoint predictions."""
 from metrics import Metric
 for key in result['checkpoints']:
  for ds in ['ptbxl','sph','cpsc2018']:
   stem=f'PRED_{key}_{ds}';receipt=read(d/(stem+'.json'));mpath=d/(stem+'_METRICS.json')
   if not receipt:continue
   if not mpath.exists():
    data=d/receipt.get('data_file',stem+'.npz')
    if sha(data)!=receipt['sha256']:raise RuntimeError('Prediction hash before metrics recovery')
    with np.load(data,allow_pickle=False) as z:
     y=z['labels'];p=z['probabilities'];mask=z['primary'].astype(bool);save(mpath,dict(primary=Metric(y[mask],p[mask]).full(),family_secondary=Metric(y,p).full()))
def gpu():
 import tensorflow as tf
 from tensorflow import keras
 tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1)
 devices=tf.config.list_physical_devices('GPU')
 if len(devices)!=1:raise RuntimeError('One GPU required')
 profile_guard=Guard(stage='train')
 try:budget=profile_guard.gpu_memory_limit_mib()
 finally:profile_guard.close()
 tf.config.set_visible_devices(devices[0],'GPU')
 if LOCAL_SESSION:tf.config.experimental.set_memory_growth(devices[0],True)
 else:tf.config.set_logical_device_configuration(devices[0],[tf.config.LogicalDeviceConfiguration(memory_limit=budget)])
 tf.config.experimental.enable_tensor_float_32_execution(False);tf.config.experimental.enable_op_determinism();keras.mixed_precision.set_global_policy('float32')
 event('GPU_CONFIG',logical_cap_MiB=None if LOCAL_SESSION else budget,profile='LOCAL_MEMORY_GROWTH' if LOCAL_SESSION else 'VM_REPRODUCTION_V1')
 return tf,keras
def build(tf,keras,seed,c):
 keras.backend.clear_session();keras.utils.set_random_seed(seed);tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
 builders={'ResNet18-1D':('resnet18_1d.py','build_resnet18'),'MobileNetV2-1D':('mobilenetv2_1d.py','build_mobilenetv2'),'LSTM2x64':('lstm_2x64.py','build_lstm')}
 architecture=c['architecture']
 if architecture=='mobilenet':
  from pinned.mobilenetv2_1d import build_mobilenetv2
  return build_mobilenetv2(alpha=c['alpha'])
 if architecture in ('lstm','gru'):
  recurrent=keras.layers.GRU if architecture=='gru' else keras.layers.LSTM
  inp=keras.Input((1000 if architecture=='gru' else None,1));x=inp
  if architecture=='gru':
   x=keras.layers.Reshape((1000//c['frame'],c['frame']),name='sample_frames')(x)
  for i in range(c['depth']):
   sequences=i+1<c['depth'] or c.get('readout') in ('average','concat')
   dropout=c.get('input_dropout',c['dropout']) if i==0 else c['dropout']
   options=dict(reset_after=True) if architecture=='gru' else {}
   x=recurrent(c['units'],return_sequences=sequences,dropout=dropout,name=f'{architecture}{i+1}',**options)(x)
  if c.get('readout')=='average':
   x=keras.layers.GlobalAveragePooling1D(name='temporal_average')(x)
  if c.get('readout')=='concat':
   average=keras.layers.GlobalAveragePooling1D(name='temporal_average')(x)
   maximum=keras.layers.GlobalMaxPooling1D(name='temporal_maximum')(x)
   x=keras.layers.Concatenate(name='temporal_average_and_maximum')([average,maximum])
  x=keras.layers.Dropout(c['dropout'])(x)
  return keras.Model(inp,keras.layers.Dense(3,activation='softmax',name='probabilities')(x),name=c['id'])
 if architecture not in builders:raise ValueError('Unregistered final-model architecture '+str(architecture))
 filename,function=builders[architecture];builder=module('final_'+filename[:-3],CODE/'pinned'/filename)
 with tf.device('/GPU:0'):return getattr(builder,function)(input_shape=(None,1),num_classes=3,dropout=.2)
def optimizer(keras,model):
 opt=keras.optimizers.AdamW(learning_rate=.0003,weight_decay=.0001,beta_1=.9,beta_2=.999,epsilon=1e-7,global_clipnorm=1.);opt.build(model.trainable_variables);return opt
def functions(tf,keras,model,opt,weights):
 cw=tf.constant(weights,dtype=tf.float32)
 seed_variables=[v for v in model.variables if 'seed_generator' in str(getattr(v,'path',v.name)) and tuple(v.shape)==(2,) and 'int' in str(v.dtype)]
 @tf.function(input_signature=[tf.TensorSpec([None,1000,1],tf.float32),tf.TensorSpec([None],tf.int32)],autograph=False)
 def step(x,y):
  with tf.device('/GPU:0'):
   with tf.GradientTape() as tape:p=model(x,training=True);loss=tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y,p)*tf.gather(cw,y))
   grads=tape.gradient(loss,model.trainable_variables)
   checks=[tf.debugging.assert_all_finite(g,'nonfinite gradient') for g in grads]
   with tf.control_dependencies(checks):opt.apply_gradients(zip(grads,model.trainable_variables))
   return loss
 @tf.function(input_signature=[tf.TensorSpec([None,1000,1],tf.float32)],autograph=False)
 def infer(x):
  # Some Keras RNN backends create an unused dropout mask at inference.
  # Preserve those tracked RNG counters so validation cannot change training.
  saved=[tf.identity(v) for v in seed_variables]
  with tf.control_dependencies(saved):p=model(x,training=False)
  with tf.control_dependencies([p]):restored=[v.value.assign(value) for v,value in zip(seed_variables,saved)]
  with tf.control_dependencies(restored):return tf.identity(p)
 return step,infer
def verify_result(d,expected_identity=None):
 r=read(d/'RESULT.json')
 if not r or r.get('status')!='COMPLETE':raise RuntimeError('Missing COMPLETE '+str(d))
 if r.get('config')!=canonical(r.get('config',{})) or r.get('seed') not in SEEDS or r.get('configuration_hash')!=(expected_identity or identity(r['config'],r['seed'])):raise RuntimeError('Checkpoint is not from the current frozen VM campaign')
 started=read(d/'STARTED.json',{})
 if started.get('configuration_hash')!=r['configuration_hash']:raise RuntimeError('Missing matching VM training admission')
 if set(r['checkpoints'])!=set(RULES) or r.get('primary_key')!='macro_f1':raise RuntimeError('Only the registered validation macro-F1 selector is permitted')
 history=read(d/'HISTORY.json')
 if not history or len(history)!=r['epochs'] or not 1<=r['epochs']<=60:raise RuntimeError('Completed epoch history invalid')
 verify_validation_history(d,dict(history=history))
 for key,v in r['checkpoints'].items():
  if sha(d/v['file'])!=v['sha256']:raise RuntimeError('Checkpoint changed')
  rec=read(d/v['validation_pred_receipt_file']);verify_validation_prediction(d,rec)
  if rec['file']!=v['validation_pred_file'] or rec['sha256']!=v['validation_pred_sha256'] or rec['model_hash']!=v['numeric_state_hash'] or rec['epoch']!=v['epoch'] or v['pointer']['model_hash']!=v['numeric_state_hash']:raise RuntimeError('Selected validation checkpoint mismatch')
 for ptr in [r['last_pointer']]+[v['pointer'] for v in r['checkpoints'].values()]:
  for name in ['arrays','rng']:
   if sha(d/ptr[name])!=ptr[name+'_sha256']:raise RuntimeError('Durable checkpoint checksum changed')
 if sha(d/'HISTORY.json')!=r['history_sha256']:raise RuntimeError('Committed history changed')
 return r
def train(c,seed,guard):
 from data import train_arrays
 from sampler import epoch_indices
 from recipes import recipe
 from pipeline import preprocess,Rule
 from metrics import Metric
 from pinned.checkpoint_state import Store
 if c['id'] not in TRAIN_ARMS:raise RuntimeError('Only the three registered VM architectures may be trained')
 if read(ROOT/'PRELAUNCH.json',{}).get('status')!='READY':raise RuntimeError('Acceptance not READY')
 d,identity=admit_training(c,seed)
 if (d/'RESULT.json').exists():
  old=verify_result(d)
  if old['configuration_hash']!=identity:raise RuntimeError('COMPLETE identity changed')
  return
 tf,keras=gpu();model=build(tf,keras,seed,c);opt=optimizer(keras,model)
 if not (d/'last.pointer.json').exists():
  save(d/'INITIAL_STATE.json',dict(initialization='random_from_registered_seed',seed=seed,model_hash=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest(),pretrained_weights_loaded=False))
 rng=np.random.default_rng(seed);arng=np.random.default_rng(np.random.SeedSequence([seed,1]));store=Store(d,model,opt,rng,tf.random.get_global_generator(),arng)
 state=dict(epoch=1,cursor=0,order=None,history=[],loss_sum=0.,examples=0,active_seconds=0.,epoch_pointers={},zero_windows=0)
 if (d/'last.pointer.json').exists():
  last=read(d/'last.pointer.json');state=store.restore(last)
  # Last epoch numeric commit can precede the auxiliary pointer-index commit.
  if state['history'] and state['cursor']==0:state['epoch_pointers'].setdefault(str(state['history'][-1]['epoch']),last)
 verify_validation_history(d,state)
 rules={k:Rule(k) for k in RULES}
 for h in state['history']:
  for rule in rules.values():rule.update(h['epoch'],h['validation'])
 if 'selector_states' in state and state['selector_states']!=selector_states(rules):raise RuntimeError('Restored selector state mismatch')
 before=time.monotonic()
 def checkpoint():
  nonlocal before
  state['selector_states']=selector_states(rules)
  state['active_seconds']+=time.monotonic()-before;ptr=store.save('last',state);before=time.monotonic()
  store.prune_uncommitted(list(state['epoch_pointers'].values())+[ptr]);return ptr
 guard.callback=checkpoint
 tx,ty,tr=train_arrays(c,'train');vx,vy,vr=train_arrays(c,'validation');xx=preprocess(vx,c);weights=recipe(c)['statistics']['class_weights'];step,infer=functions(tf,keras,model,opt,weights)
 primary=rules[c['checkpoint']]
 while state['epoch']<=60 and primary.stale<10:
  guard();epoch=state['epoch']
  if state['order'] is None:
   sampled=np.asarray(epoch_indices(c,seed,epoch),dtype='int64')
   counts=np.bincount(sampled,minlength=len(tx))
   if len(sampled)!=6560 or counts.max()>2:raise RuntimeError('Invalid virtual epoch')
   state['order']=sampled[rng.permutation(6560)].tolist()
   exposure=dict(epoch=epoch,total=6560,updates=205,unique_records=int((counts>0).sum()),max_exposure=int(counts.max()),record_ids=[r['record_id'] for r in tr],counts=counts.tolist(),class_counts=np.bincount(ty[sampled],minlength=3).tolist(),order_sha256=json_hash(state['order']))
   save(d/'EXPOSURES'/f'epoch_{epoch:02d}.json',exposure)
  for i in range(state['cursor'],6560,32):
   guard();ids=state['order'][i:i+32];z,zeros=preprocess(tx[ids],c,arng,True);value=float(step(z,np.asarray(ty[ids],dtype='int32')))
   if not np.isfinite(value):raise RuntimeError('Nonfinite training loss')
   state['zero_windows']+=zeros;state['loss_sum']+=value*len(ids);state['examples']+=len(ids);state['cursor']=i+len(ids)
   if time.monotonic()-before>=120:checkpoint()
   if i%256==0:save(ROOT/'CURRENT_WORK.json',dict(phase='TRAINING',arm=c['id'],seed=seed,epoch=epoch,cursor=state['cursor'],total=6560,validation_best=primary.best,time=time.time()))
  p=[]
  for i in range(0,len(xx),32):guard();p.append(infer(xx[i:i+32]).numpy())
  from sklearn.metrics import log_loss
  p=np.concatenate(p);m=Metric(vy,p).values();m['CE']=float(log_loss(vy,p,labels=[0,1,2]))
  for rule in rules.values():rule.update(epoch,m)
  mh=store.model_hash();validation_prediction=write_validation_prediction(d,epoch,vy,p,vr,mh)
  state['history'].append(dict(epoch=epoch,validation=m,loss=state['loss_sum']/state['examples'],model_hash=mh,validation_prediction=validation_prediction,stop=primary.stale>=10))
  state.update(epoch=epoch+1,cursor=0,order=None,loss_sum=0.,examples=0);ptr=checkpoint();state['epoch_pointers'][str(epoch)]=ptr
  # Cursor-only atomic commit records the epoch index without repeating numeric arrays.
  store.advance_cursor('last',ptr,state);save(d/'HISTORY.json',state['history']);save(d/'LAST_COMMITTED.json',dict(epoch=epoch,time=time.time(),rules={k:r.best for k,r in rules.items()}))
 last=read(d/'last.pointer.json');guard.callback=None;checkpoints={};exports={};committed_history=list(state['history']);active_seconds=state['active_seconds'];zero_windows=state['zero_windows']
 for key,rule in rules.items():
  epoch=rule.best['epoch'];ptr=state['epoch_pointers'][str(epoch)];numeric_hash=committed_history[epoch-1]['model_hash'];val=committed_history[epoch-1]['validation_prediction'];filename=exports.get(numeric_hash,'best_'+key+'.keras');dest=d/filename
  store.restore(ptr);guard()
  if not dest.exists():
   tmp=d/('writing_'+key+'.keras');model.save(tmp);os.replace(tmp,dest)
  else:
   # Interrupted export is compared with durable numerical state, never trusted by name.
   loaded=load_selected_model(keras,d,dict(file=filename,sha256=sha(dest),pointer=ptr,numeric_state_hash=numeric_hash))
   if any(not np.array_equal(a.numpy(),b.numpy()) for a,b in zip(model.variables,loaded.variables)):raise RuntimeError('Interrupted checkpoint export mismatch')
   del loaded
  exports[numeric_hash]=filename
  checkpoints[key]=dict(file=filename,sha256=sha(dest),epoch=epoch,validation=committed_history[epoch-1]['validation'],pointer=ptr,numeric_state_hash=numeric_hash,validation_pred_file=val['file'],validation_pred_sha256=val['sha256'],validation_pred_receipt_file=str(Path(val['file']).with_suffix('.json')))
 result=dict(status='COMPLETE',config=c,seed=seed,configuration_hash=identity,primary_key=c['checkpoint'],epochs=len(committed_history),checkpoints=checkpoints,last_pointer=last,active_seconds=active_seconds,source_only=True,zero_windows=zero_windows,history_sha256=sha(d/'HISTORY.json'),parameter_count=int(model.count_params()),trainable_parameter_count=int(sum(np.prod(v.shape) for v in model.trainable_variables)),time=time.time())
 save(d/'RESULT.json',result);store.finish_retention([last]+[r['pointer'] for r in checkpoints.values()]);event('RUN_COMPLETE',arm=c['id'],seed=seed,epochs=result['epochs'])
def evaluate(c,seed,guard,datasets=None,*,cpu=False,work_file=None):
 from data import dataset
 from pipeline import preprocess,windows
 from metrics import Metric
 if c['id'] not in TRAIN_ARMS:raise RuntimeError('Only registered VM models may be evaluated')
 d=directory(c,seed);result=verify_result(d);pending=[]
 datasets=datasets or ['ptbxl','sph','cpsc2018']
 if not set(datasets)<=set(['ptbxl','sph','cpsc2018']):raise ValueError('Unregistered evaluation dataset')
 for key,v in result['checkpoints'].items():
  for ds in datasets:
   stem=f'PRED_{key}_{ds}';receipt=read(d/(stem+'.json'))
   if receipt:
    if receipt['checkpoint_sha256']!=v['sha256'] or receipt['cohort_sha256']!=sha(COHORT) or sha(d/receipt.get('data_file',stem+'.npz'))!=receipt['sha256'] or receipt.get('numeric_state_hash')!=v['numeric_state_hash'] or receipt.get('configuration_hash',result['configuration_hash'])!=result['configuration_hash']:raise RuntimeError('Prediction seal mismatch')
   else:pending.append((key,ds))
 if not pending:seal_prediction_metrics(d,result);return
 if cpu:
  import tensorflow as tf
  from tensorflow import keras
  tf.config.set_visible_devices([],'GPU')
  tf.config.threading.set_intra_op_parallelism_threads(2)
  tf.config.threading.set_inter_op_parallelism_threads(1)
  tf.config.experimental.enable_tensor_float_32_execution(False)
 else:tf,keras=gpu()
 for key,v in result['checkpoints'].items():
  if not any(k==key for k,ds in pending):continue
  model=load_selected_model(keras,d,v)
  h=hashlib.sha256()
  for variable in model.variables:h.update(variable.numpy().tobytes())
  if h.hexdigest()!=v['numeric_state_hash']:raise RuntimeError('Loaded inference model numeric identity mismatch')
  @tf.function(input_signature=[tf.TensorSpec([None,1000,1],tf.float32)],autograph=False)
  def infer(x):return model(x,training=False)
  for ds in datasets:
   if (key,ds) not in pending:continue
   x,rr=dataset(ds,'internal_test' if ds=='ptbxl' else None,'family');stem=f'PRED_{key}_{ds}';dest=d/(stem+'.npz');progressfile=d/('INFER_'+key+'_'+ds+'.json')
   identity=json_hash(dict(checkpoint=v['sha256'],cohort=sha(COHORT),config=c,dataset=ds));progress=read(progressfile,dict(identity=identity,cursor=0,probabilities=[]))
   if progress['identity']!=identity:raise RuntimeError('Inference resume changed')
   output=progress['probabilities']
   for i in range(progress['cursor'],len(rr),32):
    guard();parts=[];sizes=[]
    for r in rr[i:i+32]:
     ww=windows(x[r['offset']:r['offset']+r['length'],0]);sizes.append(len(ww));parts.extend(w for start,w in ww)
     if not ww:raise RuntimeError('Eligible record lacks windows')
    z=preprocess(parts,c);p=[]
    for j in range(0,len(z),32):guard();p.append(infer(z[j:j+32]).numpy())
    p=np.concatenate(p);offset=0
    for size in sizes:output.append(p[offset:offset+size].mean(0).tolist());offset+=size
    end=min(i+32,len(rr));save(progressfile,dict(identity=identity,cursor=end,probabilities=output));save(work_file or ROOT/'CURRENT_WORK.json',dict(phase='INFERENCE',arm=c['id'],seed=seed,checkpoint=key,dataset=ds,completed=end,total=len(rr),time=time.time()))
   tmp=dest.with_suffix('.writing.npz');np.savez(tmp,probabilities=np.asarray(output),labels=np.asarray([r['class_index'] for r in rr]),record_ids=np.asarray([r['record_id'] for r in rr]),patient_ids=np.asarray([r['patient_id'] for r in rr]),primary=np.asarray([r['primary'] for r in rr]));os.replace(tmp,dest)
   save(d/(stem+'.json'),dict(status='SEALED',sha256=sha(dest),checkpoint_sha256=v['sha256'],cohort_sha256=sha(COHORT),configuration_hash=result['configuration_hash'],checkpoint_key=key,numeric_state_hash=v['numeric_state_hash'],data_file=dest.name,canonical_checkpoint_key=key,alias=False,records=len(rr),time=time.time()))
   mask=np.asarray([r['primary'] for r in rr]);out=np.asarray(output);y=np.asarray([r['class_index'] for r in rr]);save(d/(stem+'_METRICS.json'),dict(primary=Metric(y[mask],out[mask]).full(),family_secondary=Metric(y,out).full()))
  del model,infer;keras.backend.clear_session();gc.collect()
 seal_prediction_metrics(d,result)
