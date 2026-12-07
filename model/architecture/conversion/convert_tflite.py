from common import *
import numpy as np
def run(checkpoint,output,guard=None):
 os.environ['CUDA_VISIBLE_DEVICES']='-1'
 import tensorflow as tf
 from tensorflow import keras
 tf.config.set_visible_devices([],'GPU');tf.config.experimental.enable_tensor_float_32_execution(False);keras.mixed_precision.set_global_policy('float32')
 cp=native(checkpoint);dest=native(output)
 if dest.exists():raise FileExistsError('Refusing to overwrite conversion output')
 base=keras.models.load_model(cp,compile=False);cfg=base.get_config();cfg['layers'][0]['config']['batch_shape']=[1,1000,1]
 model=keras.Model.from_config(cfg);model.set_weights(base.get_weights())
 converter=tf.lite.TFLiteConverter.from_keras_model(model);converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS];converter.optimizations=[]
 blob=converter.convert();interpreter=tf.lite.Interpreter(model_content=blob,num_threads=1);interpreter.allocate_tensors()
 it=interpreter.get_input_details()[0];ot=interpreter.get_output_details()[0]
 assert list(it['shape'])==[1,1000,1] and list(ot['shape'])==[1,3]
 recipe=read(CACHE/'TRAINING_RECIPE.json');xx=np.load(CACHE/'physical.npy',mmap_mode='r');rr=[r for r in read(COHORT) if r['dataset']=='ptbxl' and r['split']=='validation' and r['primary']]
 from pinned.signal_operations import normalize
 errors=[];agree=[]
 for r in rr:
  if guard:guard()
  x,_=normalize(xx[r['offset']:r['offset']+1000,0],'source_standardization',recipe['statistics']);x=x.reshape(1,1000,1)
  ref=base(x,training=False).numpy();interpreter.reset_all_variables();interpreter.set_tensor(it['index'],x);interpreter.invoke();pred=interpreter.get_tensor(ot['index'])
  errors.append(float(abs(ref-pred).max()));agree.append(int(ref.argmax()==pred.argmax()))
 assert max(errors)<=.005 and np.mean(agree)>=.995
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)
 save(dest.with_suffix('.json'),dict(status='PASS',checkpoint_sha256=sha(cp),model_sha256=sha(dest),maxabs=max(errors),agreement=float(np.mean(agree)),validation_records=len(rr),source_statistics=recipe['statistics'],tensorflow=tf.__version__,keras=keras.__version__,builtin_only=True,class_order=CLASSES))
 print('PASS converted with source-validation parity:',dest)
