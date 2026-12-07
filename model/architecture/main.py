"""Manual ECG model preparation. No command schedules the following stage."""
import argparse,contextlib,os,sys,json,time,platform,importlib.metadata as md,subprocess
from pathlib import Path
MAIN=Path(__file__).resolve().parent
for part in ['training/engine','cohort','preprocessing','evaluation','conversion']:sys.path.insert(0,str(MAIN/part))
MODELS=['resnet','mobilenet','lstm'];DATASETS=['ptbxl','sph','cpsc2018']

@contextlib.contextmanager
def project_lock(path):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a+b') as f:
  if os.name=='nt':
   import msvcrt
   f.seek(0);f.write(b'0');f.flush();f.seek(0)
   try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   except OSError:raise RuntimeError('Another heavy project stage is active')
  else:
   import fcntl
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:raise RuntimeError('Another heavy project stage is active')
  try:yield
  finally:
   if os.name=='nt':f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
   else:fcntl.flock(f,fcntl.LOCK_UN)

def parser():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
 q=s.add_parser('doctor');q.add_argument('--gpu',action='store_true')
 s.add_parser('cohort')
 q=s.add_parser('preprocess');q.add_argument('--rebuild',action='store_true')
 for name in ['train','evaluate','validation','evaluate-tflite','convert']:
  q=s.add_parser(name);q.add_argument('--model',choices=MODELS,required=name!='convert');q.add_argument('--seed',type=int,required=name!='convert');q.add_argument('--session',required=name!='convert')
  if name in ['evaluate','evaluate-tflite']:q.add_argument('--dataset',choices=DATASETS,required=True)
  if name=='convert':q.add_argument('--checkpoint');q.add_argument('--output')
 q=s.add_parser('evaluate-checkpoint');q.add_argument('--checkpoint',required=True);q.add_argument('--session',required=True);q.add_argument('--dataset',choices=DATASETS,required=True)
 for name in ['status','verify','results','resume-ready']:
  q=s.add_parser(name);q.add_argument('--session',default='pelatihan_ulang_20261113')
  if name=='verify':q.add_argument('--inputs-only',action='store_true')
 q=s.add_parser('bootstrap');q.add_argument('--session',required=True);q.add_argument('--dataset',choices=DATASETS,required=True)
 q=s.add_parser('inspect-model');q.add_argument('--model',choices=MODELS,required=True)
 s.add_parser('smoke-gpu');return p

def environment(gpu=False):
 v=dict(python=platform.python_version(),packages={k:md.version(k) for k in ['numpy','scipy','tensorflow','keras','scikit-learn','wfdb','h5py','matplotlib','psutil']},image=os.environ.get('ECG_IMAGE_ID',os.environ.get('ECG_IMAGE','unrecorded-local-image')))
 if gpu:v['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader,nounits'],text=True).strip()
 return v

def main(argv=None):
 p=parser();a=p.parse_args(argv)
 if getattr(a,'session',None)=='eksplorasi-arsitektur' and a.command in ('train','resume-ready'):
  p.error('Use tools/start.sh or tools/resume.sh for the architecture study')
 if getattr(a,'session',None):os.environ['ECG_SESSION']=a.session
 if a.command=='convert' and not (a.checkpoint and a.output) and not (a.model and a.seed and a.session):p.error('convert requires --model --seed --session or --checkpoint --output')
 from common import verify,save,read,ROOT,RUNS,configs,SEEDS,COHORT,append,PORTABLE
 if getattr(a,'seed',None) is not None and a.seed not in SEEDS:p.error('Registered seeds20261211..20261215 only')
 if a.command=='status':
  from vm_ops import status
  print(json.dumps(status(),indent=2));return
 if a.command=='verify':
  verify()
  if a.inputs_only:print('PASS code and processed input hashes');return
  from vm_ops import verify_campaign
  print(json.dumps(verify_campaign(),indent=2));return
 if a.command=='doctor':
  verify(require_data=False);v=environment(a.gpu)
  if a.gpu:
   from safety import Guard
   g=Guard(stage='train')
   try:g.preflight()
   finally:g.close()
   import tensorflow as tf
   if len(tf.config.list_physical_devices('GPU'))!=1:raise RuntimeError('Expected one visible TensorFlow GPU')
   v['tensorflow_build']=tf.sysconfig.get_build_info()
  v['processed_ready']=read(COHORT.parent/'READY.json',{}).get('status')=='PASS'
  if v['processed_ready']:verify()
  v['library_paths']={k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']}
  print(json.dumps(v,indent=2,default=str));return
 from safety import Guard
 stage={'evaluate-tflite':'tflite','results':'report','bootstrap':'report','inspect-model':'report','validation':'report','evaluate-checkpoint':'evaluate','smoke-gpu':'smoke'}.get(a.command,a.command)
 with project_lock(ROOT.parent/'.heavy-stage.lock'):
  verify(require_data=a.command not in ['cohort','preprocess','resume-ready'])
  ROOT.mkdir(parents=True,exist_ok=True);log=ROOT/'COMMAND_LOG.jsonl';append(log,dict(time=time.time(),command=a.command,args=vars(a),state='STARTED'))
  if a.command=='resume-ready':stage=read(ROOT/'PAUSE_STATUS.json',{}).get('stage','train')
  guard=Guard(stage=stage)
  try:
   if a.command=='resume-ready':guard.resume_check();print('SAFE; rerun the interrupted command manually');return
   guard.preflight()
   if a.command=='cohort':
    from build_cohort import run
    run(guard=guard)
   elif a.command=='preprocess':
    from preprocess import run
    run(a.rebuild,guard=guard)
   elif a.command in ['train','evaluate']:
    from worker import train,evaluate
    c=configs()[MODELS.index(a.model)]
    if a.command=='train':
     v=environment(True);old=read(ROOT/'RUNTIME_ENVIRONMENT.json')
     if not v['image'].startswith('sha256:'):raise RuntimeError('Load .env.image.lock before research training; an immutable image identity is required')
     if old and old!=v:raise RuntimeError('Runtime environment changed; do not resume the frozen VM campaign')
     if old is None:save(ROOT/'RUNTIME_ENVIRONMENT.json',v)
     save(ROOT/'RUNS_DIRECTORY.json',dict(path=str(RUNS)));save(ROOT/'PRELAUNCH.json',dict(status='READY',protocol='VM_REPRODUCTION_V1',fresh_training_runs=15,seed_roster=SEEDS,reused_trained_models=0));train(c,a.seed,guard)
    else:evaluate(c,a.seed,guard,[a.dataset])
   elif a.command=='validation':
    from vm_ops import validation
    validation(configs()[MODELS.index(a.model)],a.seed)
   elif a.command=='convert':
    if a.checkpoint:
     from convert_tflite import run
     run(a.checkpoint,a.output,guard=guard)
    else:
     from vm_ops import convert
     convert(configs()[MODELS.index(a.model)],a.seed,guard)
   elif a.command=='evaluate-tflite':
    from vm_ops import evaluate_tflite
    evaluate_tflite(configs()[MODELS.index(a.model)],a.seed,a.dataset,guard)
   elif a.command=='evaluate-checkpoint':
    from evaluate_checkpoint import run
    run(a.checkpoint,a.session,a.dataset)
   elif a.command=='inspect-model':
    from vm_ops import inspect_model
    inspect_model(configs()[MODELS.index(a.model)])
   elif a.command=='smoke-gpu':
    from vm_ops import smoke_gpu
    smoke_gpu(guard)
   elif a.command=='bootstrap':
    from vm_ops import bootstrap
    bootstrap(a.dataset,guard)
   elif a.command=='results':
    from show_results import run
    run(a.session)
   append(log,dict(time=time.time(),command=a.command,args=vars(a),state='COMPLETE'))
  except BaseException as e:
   append(log,dict(time=time.time(),command=a.command,state='STOPPED',error=str(e)));raise
  finally:guard.close()

if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:sys.exit('Interrupted; last committed state retained. Follow resume instructions.')
 except Exception as exc:
  if getattr(exc,'code',None)==75:print('SAFE PAUSE: '+str(exc),file=sys.stderr);sys.exit(75)
  raise
