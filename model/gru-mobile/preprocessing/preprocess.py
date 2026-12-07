"""Bounded restartable raw→100Hz rebuild; promotes only verified new workspace data."""
from common import *
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly

def ratio_100(fs):
 if not float(fs).is_integer() or fs<=0:raise ValueError('An integer native sampling rate is required')
 return Fraction(100,int(fs))
def eligible(samples,fs):return fs>0 and int(samples)>=10*fs

def compare_cache(reference,rebuilt,chunk=262144):
 a=np.load(reference,mmap_mode='r');b=np.load(rebuilt,mmap_mode='r')
 if a.shape!=b.shape or a.dtype!=b.dtype:raise RuntimeError('Rebuild shape/dtype mismatch')
 maximum=0.
 for start in range(0,len(a),chunk):
  aa=a[start:start+chunk];bb=b[start:start+chunk]
  if not np.isfinite(bb).all() or not np.allclose(aa,bb,atol=1e-10,rtol=1e-10):raise RuntimeError('Raw rebuild differs from frozen cache at '+str(start))
  maximum=max(maximum,float(np.max(np.abs(aa-bb),initial=0)))
 return dict(shape=list(a.shape),dtype=str(a.dtype),max_abs=maximum,atol=1e-10,rtol=1e-10,bitwise_file_equal=sha(reference)==sha(rebuilt))

def source_statistics(path,recipe):
 x=np.load(path,mmap_mode='r');rr=recipe['records']
 # Only59.7MB for7,459 unique source windows, not target waveforms.
 values=np.asarray([x[int(r['offset']):int(r['offset'])+1000,0] for r in rr],dtype='float64');counts=np.bincount([int(r['class_index']) for r in rr],minlength=3)
 result=dict(mean_mV=float(values.mean()),population_std_mV=float(values.std(ddof=0)),class_weights=(len(rr)/(3*counts)).tolist(),records=len(rr),points=int(values.size),source_class_counts=counts.tolist(),fit_unique_records=True,fit_before_augmentation=True,fit_on_exposures=False)
 old=recipe['statistics']
 for key in ('mean_mV','population_std_mV'):
  if not np.isclose(result[key],old[key],atol=1e-12,rtol=1e-10):raise RuntimeError('Source normalization statistic changed '+key)
 if not np.allclose(result['class_weights'],old['class_weights'],atol=1e-14,rtol=0):raise RuntimeError('Source class weighting changed')
 return dict(status='PASS',recomputed=result,frozen=old,normalization_not_fitted_to_targets=True)

def run(rebuild=False,guard=None):
 from build_cohort import _require_workspace,raw_path,validate_membership
 _require_workspace()
 if not rebuild:
  if read(CACHE/'READY.json',{}).get('status')!='PASS':raise RuntimeError('No rebuilt cache. Run preprocess --rebuild first')
  verify();print('PASS: verified active cache rebuilt from raw');return
 if read(CACHE/'COHORT_QA.json',{}).get('status')!='PASS':raise RuntimeError('Run cohort stage first')
 rr=read(COHORT);recipe=read(CACHE/'TRAINING_RECIPE.json');validate_membership(rr,recipe)
 ref=REFERENCE/'physical.npy';expected=read(REFERENCE/'REFERENCE_MANIFEST.json')
 if expected.get('physical.npy')!=sha(ref):raise RuntimeError('Reference physical cache changed')
 fingerprint=json_hash(dict(cohort=sha(COHORT),recipe=sha(CACHE/'TRAINING_RECIPE.json'),reference=sha(ref),implementation='raw100_vm_v1_integer_ratio'))
 final=CACHE/'physical.npy';ready=read(CACHE/'READY.json',{})
 def seal(result):
  save(CACHE/'MANIFEST.json',{name:sha(CACHE/name) for name in ('COHORT.json','TRAINING_RECIPE.json','INDEX.json','physical.npy','STATISTICS_VERIFIED.json')})
  save(CACHE/'READY.json',result)
  save(ROOT/'CURRENT_WORK.json',dict(phase='PREPROCESS_COMPLETE',completed=len(rr),total=len(rr),time=time.time()))
  return result
 if ready.get('status')=='PASS':
  if ready.get('fingerprint')!=fingerprint or sha(final)!=ready['physical_sha256']:raise RuntimeError('Completed preprocessing identity changed')
  print('ALREADY COMPLETE: verified rebuilt cache, no raw reread');return ready
 if final.exists():
  committed=read(CACHE/'PREPROCESS_VERIFIED.json',{})
  if committed.get('fingerprint')!=fingerprint or committed.get('physical_sha256')!=sha(final):raise RuntimeError('Unsealed final cache; inspect instead of replacing it')
  print('Recovered verified cache promotion; no raw reread');return seal(committed)
 import wfdb,tarfile,io,h5py
 shape=np.load(ref,mmap_mode='r').shape;dest=CACHE/'physical.building.npy';statefile=CACHE/'PREPROCESS_STATE.json'
 state=read(statefile,dict(fingerprint=fingerprint,completed=[]))
 if state['fingerprint']!=fingerprint:raise RuntimeError('Resume rebuild identity mismatch')
 if dest.exists()!=(statefile.exists()):raise RuntimeError('Ambiguous rebuild state; inspect instead of overwriting')
 done=set(state['completed']);x=np.lib.format.open_memmap(dest,mode='r+' if dest.exists() else 'w+',dtype='float64',shape=shape);last_commit=time.monotonic()
 def checkpoint():
  nonlocal last_commit
  x.flush();save(statefile,dict(fingerprint=fingerprint,completed=sorted(done),records=len(rr),time=time.time()))
  last_commit=time.monotonic()
 checkpoint()
 if guard:guard.callback=checkpoint
 def store(i,r,a):
  if len(a)!=int(r['length']) or not np.isfinite(a).all():raise RuntimeError('Rebuilt native length/nonfinite '+str(r['record_id']))
  offset=int(r['offset']);x[offset:offset+len(a),0]=a;done.add(i)
  if len(done)%100==0:
   checkpoint();save(ROOT/'CURRENT_WORK.json',dict(phase='PREPROCESSING',completed=len(done),total=len(rr),time=time.time()))
 def tick():
  if guard:guard()
  if time.monotonic()-last_commit>=120:checkpoint()
 try:
  for i,r in enumerate(rr):
   if i in done or r['dataset']=='sph':continue
   tick();header=raw_path(r['header_path']);wave=raw_path(r['waveform_path'])
   if sha(header)!=r['header_sha256'] or sha(wave)!=r['waveform_sha256']:raise RuntimeError('Raw hash changed '+str(r['record_id']))
   h=wfdb.rdheader(str(header.with_suffix('')))
   if h.sig_name.count('I')!=1 or not eligible(h.sig_len,h.fs):raise RuntimeError('LeadI/native duration')
   rec=wfdb.rdrecord(str(header.with_suffix('')),channels=[h.sig_name.index('I')])
   if rec.units!=['mV'] or len(rec.p_signal)!=int(r['native_samples']) or float(rec.fs)!=float(r['native_fs']):raise RuntimeError('Native unit/sample/rate mismatch')
   q=ratio_100(rec.fs);store(i,r,resample_poly(rec.p_signal[:,0].astype('float64'),q.numerator,q.denominator,window=('kaiser',5.),padtype='constant',cval=0.))
  sph={str(r['record_id']):(i,r) for i,r in enumerate(rr) if r['dataset']=='sph' and i not in done}
  if sph:
   with tarfile.open(RAW/'sph/records.tar.gz','r|*') as tar:
    for member in tar:
     tick();rid=Path(member.name).stem
     if not member.isfile() or not member.name.endswith('.h5') or rid not in sph:continue
     i,r=sph.pop(rid);blob=tar.extractfile(member).read()
     if hashlib.sha256(blob).hexdigest()!=r['file_sha256']:raise RuntimeError('SPH raw member changed '+rid)
     with h5py.File(io.BytesIO(blob),'r') as h:raw=np.asarray(h['ecg'][0,:],dtype='<f2')
     if not eligible(len(raw),500) or hashlib.sha256(raw.tobytes()).hexdigest()!=r['sha256_native_LeadI']:raise RuntimeError('SPH LeadI native identity '+rid)
     store(i,r,resample_poly(raw.astype('float64'),1,5,window=('kaiser',5.),padtype='constant',cval=0.))
   if sph:raise RuntimeError('Missing SPH archive records: '+str(len(sph)))
  checkpoint()
  if len(done)!=len(rr):raise RuntimeError('Incomplete rebuild coverage')
  parity=compare_cache(ref,dest);stats=source_statistics(dest,recipe);save(CACHE/'STATISTICS_VERIFIED.json',stats)
  result=dict(status='PASS',fingerprint=fingerprint,rebuilt_from_raw_on_this_workspace=True,records=len(rr),physical_sha256=sha(dest),comparison=parity,source_statistics_receipt='STATISTICS_VERIFIED.json',time=time.time())
  save(CACHE/'PREPROCESS_VERIFIED.json',result)
  del x;x=None
  if final.exists():raise RuntimeError('Refusing to replace a cache without a matching completed receipt')
  os.replace(dest,final)
  seal(result)
  print('PASS: raw rebuild matches frozen reference; new VM cache is ACTIVE.');return result
 finally:
  if guard:guard.callback=None
  if x is not None:x.flush()
