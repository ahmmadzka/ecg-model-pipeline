"""Materialize audited final training recipe membership; frozen selection/QC is a reused input."""
from common import *
import ast,collections,shutil
from pathlib import PurePosixPath
FILES=('COHORT.json','TRAINING_RECIPE.json','INDEX.json')
def _require_workspace():
 if not os.environ.get('ECG_DATA_ROOT'):raise RuntimeError('Set ECG_DATA_ROOT to a separate workspace; original datasets are read-only references')
 if CACHE.resolve()==REFERENCE.resolve():raise RuntimeError('Processed workspace must differ from reference')
def raw_path(value):
 if not str(value).startswith('@RAW/'):raise ValueError('Frozen raw path is not portable: '+str(value))
 part=PurePosixPath(str(value)[5:])
 if part.is_absolute() or '..' in part.parts or ':' in str(part) or '\\' in str(part):raise ValueError('Raw path escapes dataset root')
 # Imported archives reject links. Lexical containment avoids resolving25k
 # individual NTFS/WSL paths; content identity is enforced by frozen hashes.
 return RAW/Path(*part.parts)

def validate_membership(rr,recipe):
 tr=recipe['records'];keys=[(r['dataset'],str(r['record_id'])) for r in rr]
 if len(keys)!=len(set(keys)):raise RuntimeError('Duplicate frozen cohort identity')
 source_keys=[(r['dataset'],str(r['record_id'])) for r in tr]
 if len(source_keys)!=len(set(source_keys)):raise RuntimeError('Duplicate unique-source record')
 if len(tr)!=7459 or [sum(r['class_index']==k for r in tr) for k in range(3)]!=[5850,488,1121]:raise RuntimeError('final training recipe source counts')
 if any(r['dataset']!='ptbxl' or r['split']!='train' or int(r['fold']) not in range(1,9) or int(r['length'])!=1000 for r in tr):raise RuntimeError('Source split/window changed')
 lookup={k:r for k,r in zip(keys,rr)}
 for r in tr:
  original=lookup[(r['dataset'],str(r['record_id']))]
  for field in ('class_index','patient_id','split','fold','offset','length','native_labels'):
   if r[field]!=original[field]:raise RuntimeError('Source identity changed: '+field)
 patients={s:{str(r['patient_id']) for r in rr if r['dataset']=='ptbxl' and r['split']==s} for s in ('train','validation','internal_test')}
 if any(patients[a]&patients[b] for a,b in (('train','validation'),('train','internal_test'),('validation','internal_test'))):raise RuntimeError('Patient overlap')
 primary={};family={}
 for ds,split,n,f in [('ptbxl','validation',773,879),('ptbxl','internal_test',778,904),('sph','external',14575,15856),('cpsc2018','external',2808,2808)]:
  rows=[r for r in rr if r['dataset']==ds and r['split']==split]
  if sum(bool(r['primary']) for r in rows)!=n or len(rows)!=f:raise RuntimeError('Evaluator count changed '+ds+' '+split)
  primary[ds+'_'+split]=n;family[ds+'_'+split]=f
 import numpy as np
 expected=np.asarray(recipe['expected_exposures'],dtype='float64');y=np.asarray([r['class_index'] for r in tr])
 if len(expected)!=7459 or not np.isfinite(expected).all() or (expected<=0).any() or (expected>2+1e-10).any():raise RuntimeError('final training recipe support/repeat cap')
 quota=[float(expected[y==k].sum()) for k in range(3)]
 if not np.allclose(quota,[5145,429,986],atol=1e-8,rtol=0):raise RuntimeError('final training recipe class quota')
 incomplete=np.asarray([r['class_index']==2 and r['subtype']=='incomplete' for r in tr]);fraction=float(expected[incomplete].sum()/expected[y==2].sum())
 if abs(fraction-.35)>1e-12:raise RuntimeError('final training recipe IRBBB expected dose changed')
 if not recipe.get('sampling_stream_identity'):raise RuntimeError('Missing registered sampling RNG identity')
 return dict(source_records=7459,source_class_counts=[5850,488,1121],primary_counts=primary,family_counts=family,class_quotas=[5145,429,986],expected_IRBBB_fraction=fraction,exposures_per_epoch=6560,batches_per_epoch=205,max_exposure=2,patient_overlap=0)

def audit_native(rr,guard=None):
 def tick():
  if guard:guard()
 with (RAW/'ptbxl/ptbxl_database.csv').open(encoding='utf-8-sig',newline='') as f:ptb={str(r['ecg_id']):r for r in csv.DictReader(f)}
 with (REFERENCE/'native/sph_metadata.csv').open(encoding='utf-8-sig',newline='') as f:sph={r['ECG_ID']:r for r in csv.DictReader(f)}
 checked=collections.Counter()
 for i,r in enumerate(rr):
  tick();ds=r['dataset'];rid=str(r['record_id'])
  if float(r['native_samples'])/float(r['native_fs'])<10:raise RuntimeError('Native duration below10 seconds '+rid)
  if not r.get('eligible',True) or r.get('exclusion_reason'):raise RuntimeError('Ineligible frozen member '+rid)
  if r['class_name']!=CLASSES[int(r['class_index'])]:raise RuntimeError('Class order mismatch')
  if ds=='ptbxl':
   native=ptb[rid]
   if str(native['patient_id'])!=str(r['patient_id']) or int(native['strat_fold'])!=int(r['fold']) or ast.literal_eval(native['scp_codes'])!=r['native_labels']:raise RuntimeError('PTB native annotation mismatch '+rid)
  elif ds=='sph':
   native=sph[rid]
   if native['Patient_ID']!=str(r['patient_id']) or native['AHA_Code']!=r['native_expression'] or int(native['N'])!=int(r['native_samples']):raise RuntimeError('SPH native annotation mismatch '+rid)
  elif ds!='cpsc2018':raise RuntimeError('Unknown dataset')
  if ds!='sph':
   header=raw_path(r['header_path']);wave=raw_path(r['waveform_path'])
   if sha(header)!=r['header_sha256'] or sha(wave)!=r['waveform_sha256']:raise RuntimeError('Raw hash changed '+rid)
   if ds=='cpsc2018':
    dx=next((line.partition(':')[2].strip() for line in header.read_text().splitlines() if line.startswith('# Dx:')),None);codes={code.strip() for code in dx.split(',')} if dx else set()
    if codes!=set(r['native_labels']):raise RuntimeError('CPSC native label mismatch '+rid)
  checked[ds]+=1
  if i%256==0:save(ROOT/'CURRENT_WORK.json',dict(phase='COHORT_AUDIT',completed=i,total=len(rr),time=time.time()))
 return dict(accepted_records_checked=dict(checked),native_annotations_checked=True,raw_header_waveform_hashes_checked=True,SPH_waveform_hash_check='during streamed preprocessing',selection_authority='reused frozen native label/QC/dedup ledger; no new diagnosis or cohort search')

def run(guard=None):
 _require_workspace();CACHE.mkdir(parents=True,exist_ok=True)
 if not (REFERENCE/'REFERENCE_MANIFEST.json').exists():raise RuntimeError('Missing imported reference manifest')
 manifest=read(REFERENCE/'REFERENCE_MANIFEST.json')
 for filename in FILES:
  p=REFERENCE/filename
  if manifest.get(filename)!=sha(p):raise RuntimeError('Reference metadata hash changed '+filename)
 rr=read(REFERENCE/'COHORT.json');recipe=read(REFERENCE/'TRAINING_RECIPE.json');qa=validate_membership(rr,recipe);qa.update(audit_native(rr,guard))
 for filename in FILES:
  dest=CACHE/filename
  if dest.exists() and sha(dest)!=manifest[filename]:raise RuntimeError('Existing materialized cohort differs '+filename)
  if not dest.exists():
   tmp=dest.with_suffix('.copying');shutil.copyfile(REFERENCE/filename,tmp);os.replace(tmp,dest)
 manifest=read(CACHE/'MANIFEST.json',{})
 manifest.update({name:sha(CACHE/name) for name in FILES});save(CACHE/'MANIFEST.json',manifest)
 qa.update(status='PASS',frozen_membership_order_preserved=True,metadata_only=True,cache_not_ready_until_preprocess=not (CACHE/'READY.json').exists(),reference_hashes={name:sha(REFERENCE/name) for name in FILES},time=time.time());save(CACHE/'COHORT_QA.json',qa)
 save(ROOT/'CURRENT_WORK.json',dict(phase='COHORT_COMPLETE',completed=len(rr),total=len(rr),time=time.time()))
 print('PASS: frozen final training recipe materialized and audited. Run preprocessing manually next.');return qa
