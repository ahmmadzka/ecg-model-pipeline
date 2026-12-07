"""Evaluate a local final final training recipe checkpoint without admitting a training run."""
from common import *
import numpy as np
def run(checkpoint,session,ds):
 import tensorflow as tf
 from tensorflow import keras
 from data import dataset
 from pipeline import preprocess,windows
 from metrics import Metric
 tf.config.experimental.enable_tensor_float_32_execution(False);keras.mixed_precision.set_global_policy('float32')
 verify();cp=native(checkpoint);model=keras.models.load_model(cp,compile=False)
 @tf.function(input_signature=[tf.TensorSpec([None,1000,1],tf.float32)],autograph=False)
 def infer(z):return model(z,training=False)
 x,rr=dataset(ds,'internal_test' if ds=='ptbxl' else None,'family')
 dest=MAIN/'results'/session/'checkpoint_evaluation';stem=dest/f'{model.name}_{ds}'
 identity=json_hash(dict(checkpoint=sha(cp),cohort=sha(COHORT),recipe=sha(CACHE/'TRAINING_RECIPE.json')))
 receipt=read(stem.with_suffix('.json'))
 if receipt:
  if receipt['identity']!=identity or sha(stem.with_suffix('.npz'))!=receipt['sha256']:raise RuntimeError('Existing evaluation differs')
  print('Already complete:',stem);return
 probs=[]
 for i in range(0,len(rr),32):
  parts=[];sizes=[]
  for r in rr[i:i+32]:
   ww=windows(x[r['offset']:r['offset']+r['length'],0]);parts.extend(w for start,w in ww);sizes.append(len(ww))
  z=preprocess(parts,configs()[0]);p=np.concatenate([infer(z[j:j+32]).numpy() for j in range(0,len(z),32)])
  cursor=0
  for n in sizes:probs.append(p[cursor:cursor+n].mean(0));cursor+=n
 p=np.array(probs);y=np.array([r['class_index'] for r in rr]);mask=np.array([r['primary'] for r in rr],bool)
 dest.mkdir(parents=True,exist_ok=True);target=stem.with_suffix('.npz');tmp=target.with_suffix('.tmp.npz')
 np.savez(tmp,probabilities=p,labels=y,primary=mask,record_ids=np.array([r['record_id'] for r in rr]),patient_ids=np.array([str(r['patient_id']) for r in rr]));os.replace(tmp,target)
 save(stem.with_suffix('.json'),dict(status='COMPLETE',identity=identity,checkpoint=str(cp),sha256=sha(target),primary=Metric(y[mask],p[mask]).full(),family_secondary=Metric(y,p).full()))
 print('PASS evaluation:',stem)
