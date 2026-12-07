"""Synthetic CPU acceptance, never a research admission or a GPU result.

Production bootstrap remains B=10000. B=32 here tests checkpoint/draw semantics
quickly; its statistical intervals are fixture output, not research evidence.
"""
import os,sys,tempfile,unittest,json,random
from pathlib import Path
from unittest.mock import patch
import numpy as np
MAIN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(MAIN/'training/engine'))

def temporary():
 root=os.environ.get('ECG_TEST_TMPDIR')
 if root:Path(root).mkdir(parents=True,exist_ok=True)
 return tempfile.TemporaryDirectory(prefix='ecg-synthetic-cpu-',dir=root)

class CpuResumeAcceptance(unittest.TestCase):
 def test_actual_store_augmentation_resume_and_validation_rng_neutrality(self):
  os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_DETERMINISTIC_OPS='1',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
  try:import tensorflow as tf
  except ImportError:self.skipTest('TensorFlow missing; run this explicit CPU acceptance in the locked image')
  from tensorflow import keras
  tf.config.set_visible_devices([],'GPU')
  # Other acceptance tests may have initialized TF already. Never alter math policy.
  try:tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
  except RuntimeError:pass
  tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False);keras.mixed_precision.set_global_policy('float32')
  from worker import optimizer,functions
  from pinned.checkpoint_state import Store
  from pinned.signal_operations import augment,normalize
  stats=dict(mean_mV=-.0020394792962952933,population_std_mV=.17551862287584283)
  seed=910013;raw=np.random.default_rng(101).normal(0,.15,(64,1000));labels=np.arange(64,dtype='int32')%3
  def build(folder):
   keras.backend.clear_session();keras.utils.set_random_seed(seed);tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
   x=keras.Input((1000,1));z=keras.layers.Conv1D(4,5,padding='same',use_bias=False)(x);z=keras.layers.BatchNormalization()(z);z=keras.layers.ReLU()(z);z=keras.layers.GlobalAveragePooling1D()(z);z=keras.layers.Dropout(.2)(z);out=keras.layers.Dense(3,activation='softmax')(z)
   model=keras.Model(x,out);opt=optimizer(keras,model);rng=np.random.default_rng(seed);arng=np.random.default_rng(np.random.SeedSequence([seed,1]));store=Store(folder,model,opt,rng,tf.random.get_global_generator(),arng)
   step,infer=functions(tf,keras,model,opt,[1.,1.,1.]);return model,opt,rng,arng,store,step,infer
  def batch(ids,arng):
   return np.asarray([normalize(augment(raw[i],arng)[0],'source_standardization',stats)[0][:,None] for i in ids],dtype='float32')
  def one_step(bundle,state):
   model,opt,rng,arng,store,step,infer=bundle
   if state['order'] is None:state['order']=rng.permutation(64).tolist()
   ids=state['order'][state['cursor']:state['cursor']+32];x=batch(ids,arng);loss=float(step(x,labels[ids]));state['cursor']+=len(ids);state['history'].append(loss)
   return x,loss
  def snapshot(bundle):
   model,opt,rng,arng,store,step,infer=bundle
   return dict(model=[v.numpy().copy() for v in model.variables],optimizer=[v.numpy().copy() for v in opt.variables],shuffle=rng.bit_generator.state,augmentation=arng.bit_generator.state,tf=tf.random.get_global_generator().state.numpy().copy(),python=random.getstate(),numpy=np.random.get_state())
  with temporary() as td:
   base=Path(td);(base/'continuous').mkdir();(base/'interrupted').mkdir()
   initial=lambda:dict(epoch=1,cursor=0,order=None,history=[],selector=dict(best=None,stale=0))
   continuous=build(base/'continuous');cs=initial();one_step(continuous,cs);_,continuous_loss=one_step(continuous,cs);expected=snapshot(continuous)
   interrupted=build(base/'interrupted');state=initial();x,first_loss=one_step(interrupted,state)
   before=snapshot(interrupted)
   for _ in range(2):interrupted[-1](x).numpy()
   after=snapshot(interrupted)
   for a,b in zip(before['model'],after['model']):np.testing.assert_array_equal(a,b)
   self.assertEqual(before['augmentation'],after['augmentation']);np.testing.assert_array_equal(before['tf'],after['tf'])
   pointer=interrupted[4].save('last',state)
   fresh=build(base/'interrupted');restored=fresh[4].restore(pointer)
   self.assertEqual(32,restored['cursor']);self.assertEqual(first_loss,restored['history'][0]);self.assertEqual(state['selector'],restored['selector'])
   _,resumed_loss=one_step(fresh,restored);actual=snapshot(fresh)
   self.assertEqual(continuous_loss,resumed_loss);self.assertEqual(cs,restored)
   for key in ['model','optimizer']:
    for a,b in zip(expected[key],actual[key]):np.testing.assert_array_equal(a,b)
   self.assertEqual(expected['shuffle'],actual['shuffle']);self.assertEqual(expected['augmentation'],actual['augmentation']);self.assertEqual(expected['python'],actual['python'])
   np.testing.assert_array_equal(expected['tf'],actual['tf']);np.testing.assert_array_equal(expected['numpy'][1],actual['numpy'][1]);self.assertEqual(expected['numpy'][2:],actual['numpy'][2:])

class BootstrapAcceptance(unittest.TestCase):
 def setUp(self):
  import metrics
  self.m=metrics;self.y=np.tile(np.arange(3),10);self.p=np.full((30,3),.1);self.p[np.arange(30),self.y]=.8;other=self.p.copy();other[::7]=np.roll(other[::7],1,axis=1);self.ps=[self.p,other];self.patients=np.asarray([str(i//2) for i in range(30)]);self.unique,self.inv=np.unique(self.patients,return_inverse=True)
 def test_serial_and_parallel_replicates_are_identical(self):
  from concurrent.futures import ProcessPoolExecutor
  import multiprocessing as mp
  jobs=[(0,16,20261026),(16,32,20261026)]
  self.m.bs_init(self.y,self.ps,self.inv,len(self.unique));serial=sum([self.m.bs_chunk(j) for j in jobs],[])
  with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=self.m.bs_init,initargs=(self.y,self.ps,self.inv,len(self.unique))) as pool:parallel=sum(list(pool.map(self.m.bs_chunk,jobs)),[])
  self.assertEqual(serial,parallel);self.assertEqual(32,len(parallel))
 def test_resume_after_committed_wave_does_not_duplicate(self):
  with temporary() as td:
   base=Path(td);calls=[0]
   def interrupt():
    calls[0]+=1
    if calls[0]==3:raise RuntimeError('synthetic pause after16committed replicates')
   with patch.object(self.m,'ROOT',base/'session'):
    with self.assertRaisesRegex(RuntimeError,'synthetic pause'):self.m.analyze('fixture',self.y,self.ps,self.patients,base/'resumed',interrupt,B=32,workers=1)
    self.assertEqual(16,json.loads((base/'resumed/STATE.json').read_text())['completed'])
    resumed=self.m.analyze('fixture',self.y,self.ps,self.patients,base/'resumed',lambda:None,B=32,workers=2)
    continuous=self.m.analyze('fixture',self.y,self.ps,self.patients,base/'continuous',lambda:None,B=32,workers=2)
   np.testing.assert_array_equal(np.load(base/'resumed/replicates.npy'),np.load(base/'continuous/replicates.npy'))
   self.assertEqual(resumed['summary'],continuous['summary']);self.assertEqual(32,resumed['bootstrap']['B']);self.assertEqual(32,json.loads((base/'resumed/STATE.json').read_text())['completed'])

if __name__=='__main__':unittest.main()
