"""Portable ECG data IO. Results are isolated by training session."""
import csv,hashlib,importlib.util,json,os,sys,time,re,numbers
from pathlib import Path
sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
MAIN=CODE.parents[1]
WORK=MAIN.parents[1] if len(MAIN.parents)>1 else MAIN.parent
session=os.environ.get('ECG_SESSION','inspection')
if not re.fullmatch(r'[A-Za-z0-9_-]+',session):raise ValueError('Invalid session')
PORTABLE=bool(os.environ.get('ECG_DATA_ROOT'))
DATA_ROOT=Path(os.environ.get('ECG_DATA_ROOT',str(MAIN/'datasets'))).resolve()
REFERENCE=DATA_ROOT/'reference'
RAW=DATA_ROOT/'raw'
if session=='local-architecture':
 RAW=Path(os.environ['ECG_FROZEN_DATA'])/'raw'
 REFERENCE=Path(os.environ['ECG_FROZEN_DATA'])/'reference'
CACHE=DATA_ROOT/'processed' if PORTABLE else MAIN/'datasets'
ROOT=Path(os.environ.get('ECG_OUTPUT_ROOT',str(MAIN/'results'))).resolve()/session
ARTIFACTS=ROOT;RUNS=ROOT/'runs';COHORT=CACHE/'COHORT.json'
SEEDS=list(range(20261211,20261216))
CLASSES=['Normal','LBBB','RBBB'];ARMS=['RESNET18_1D','MOBILENETV2_1D','LSTM_2X64'];TRAIN_ARMS=ARMS
def native(s):
 s=str(s)
 if os.name=='nt' and s.startswith('/mnt/'):return Path(s[5].upper()+':/'+s[7:])
 if os.name!='nt' and len(s)>2 and s[1]==':':return Path('/mnt/'+s[0].lower()+s[2:].replace('\\','/'))
 return Path(s.replace('\\','/') if os.name!='nt' else s)
def sha(p):
 h=hashlib.sha256()
 with native(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p,default=None):return json.loads(native(p).read_text(encoding='utf-8-sig')) if native(p).exists() else default
def save(p,value):
 p=native(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 with tmp.open('w',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def append(p,value):
 p=native(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf-8') as f:f.write(json.dumps(value)+'\n');f.flush();os.fsync(f.fileno())
def event(kind,**kw):append(ROOT/'EVENTS.jsonl',dict(time=time.time(),kind=kind,**kw))
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,native(p));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def json_hash(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
ARCH_STUDY=read(MAIN/'configs/architecture_study.json')
STUDY_SESSION=session=='eksplorasi-arsitektur'
if STUDY_SESSION: TRAIN_ARMS=[ARMS[0],*ARCH_STUDY['models']]
LOCAL_SESSION=session=='local-architecture'
if LOCAL_SESSION:
 ARCH_STUDY=read(MAIN/'configs/local_architecture.json')
 TRAIN_ARMS=list(ARCH_STUDY['models'])

def configs():
 return [dict(id=i,architecture=a,normalization='source_standardization',filter_hz=0.,augmentation='waveform_augmentation',checkpoint='macro_f1',lr=.0003,weight_decay=.0001,weighting='inverse',dropout=.2,stem_conv_stride=2,stem_pool_stride=2) for i,a in zip(ARMS,['ResNet18-1D','MobileNetV2-1D','LSTM2x64'])]
def canonical(c):
 key=c if isinstance(c,str) else c['id']
 if key in ARCH_STUDY['models']:
  spec=ARCH_STUDY['models'][key]
  return dict(configs()[0],id=key,architecture=spec['family'],**{k:v for k,v in spec.items() if k!='family'})
 return next(x for x in configs() if x['id']==key)
def directory(c,seed):return RUNS/f'{canonical(c)["id"]}_s{int(seed)}'
def identity(c,seed):return json_hash(dict(campaign='VM_REPRODUCTION_V1',config=canonical(c),seed=int(seed),cohort=sha(COHORT),recipe=sha(CACHE/'TRAINING_RECIPE.json'),code_manifest=sha(MAIN/'SOURCE_MANIFEST.json')))
def admit_training(c,seed):
 if not isinstance(seed,numbers.Integral) or isinstance(seed,bool) or int(seed) not in SEEDS:raise ValueError('Only the five integer registered seeds20261211..20261215 are permitted')
 if LOCAL_SESSION and (c.get('id') not in TRAIN_ARMS or seed not in ARCH_STUDY['seeds']):raise ValueError('Outside local campaign roster')
 if LOCAL_SESSION:
  decision=read(ROOT/'SELECTION.json',{})
  if seed in ARCH_STUDY['screening']:
   allowed=c['id']==ARCH_STUDY['candidate']
  else:
   allowed=decision.get('status')=='LOCKED' and c['id']==decision.get('winner') and seed in ARCH_STUDY['extra']
  if not allowed:raise ValueError('Outside the frozen screening or selected-model roster')
 if c!=canonical(c):raise ValueError('Training configuration differs from registered final training recipe')
 if not PORTABLE:raise RuntimeError('Fresh VM training requires explicit ECG_DATA_ROOT and a rebuilt verified cache')
 ready=read(CACHE/'READY.json',{})
 if ready.get('status')!='PASS' or not ready.get('rebuilt_from_raw_on_this_workspace'):raise RuntimeError('Rebuild and verify preprocessing before training')
 if STUDY_SESSION:
  roster=read(ROOT/'FINALISTS.json',[])
  if seed not in [ARCH_STUDY['screen_seed'],*ARCH_STUDY['repeat_seeds']] or (c['id']!=ARMS[0] and seed!=ARCH_STUDY['screen_seed'] and c['id'] not in roster):raise ValueError('Outside frozen study roster')
 d=directory(c,seed);v=dict(configuration_hash=identity(c,seed),config=c,seed=int(seed),time=time.time());old=read(d/'STARTED.json')
 ledger=ROOT/'ADMISSION_LEDGER.jsonl';entries=[json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []
 allkeys=[(x['config']['id'],int(x['seed'])) for x in entries]
 limit=ARCH_STUDY['maximum_new_runs'] if LOCAL_SESSION else 14 if STUDY_SESSION else 15
 if len(allkeys)!=len(set(allkeys)) or len(entries)>limit:raise RuntimeError('Admission ledger duplicate or excess run')
 key=(c['id'],int(seed));prior=[x for x in entries if (x['config']['id'],int(x['seed']))==key]
 if old:
  if len(prior)!=1 or old['configuration_hash']!=v['configuration_hash'] or prior[0]['configuration_hash']!=v['configuration_hash']:raise RuntimeError('Started run and admission ledger identity disagree')
 if not old:
  if prior:
   if len(prior)!=1 or prior[0]['configuration_hash']!=v['configuration_hash']:raise RuntimeError('Admission identity mismatch')
   save(d/'STARTED.json',prior[0]);return d,v['configuration_hash']
  if len(entries)>=limit:raise RuntimeError('Admission ledger at campaign limit')
  if (d/'last.pointer.json').exists():raise RuntimeError('Orphan checkpoint without this campaign admission; old weights cannot initialize a VM run')
  # The project lock is held by main.py. Append first: a crash before STARTED
  # is recovered by reusing the existing admission, never by adding a seed.
  append(ledger,v);save(d/'STARTED.json',v)
 return d,v['configuration_hash']
def verify(*args,require_data=True,**kw):
 if require_data:
  if PORTABLE:
   ready=read(CACHE/'READY.json',{})
   if ready.get('status')!='PASS' or not ready.get('rebuilt_from_raw_on_this_workspace') or not (CACHE/'physical.npy').exists() or ready.get('physical_sha256')!=sha(CACHE/'physical.npy'):raise RuntimeError('Processed cache is not a verified raw rebuild; run cohort and preprocess --rebuild')
  manifest=read(CACHE/'MANIFEST.json')
  if not manifest:raise RuntimeError('Missing processed dataset manifest; run cohort then preprocess --rebuild')
  for p,h in manifest.items():
   target=MAIN/p if p.startswith('datasets/') else CACHE/p
   if sha(target)!=h:raise RuntimeError('Dataset/config changed: '+p)
 for p,h in read(MAIN/'SOURCE_MANIFEST.json').items():
  if sha(MAIN/p)!=h:raise RuntimeError('Code/dependency changed; version and refreeze before a new session: '+p)
def valid_admission(c,seed,existing=None,**kw):
 if existing and existing['configuration_hash']!=identity(c,seed):raise RuntimeError('Identity mismatch')
 return identity(c,seed)
