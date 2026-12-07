"""Fixed3-class metrics and resumable cluster bootstrap; no target fitting."""
from common import *
import numpy as np

class Metric:
 def __init__(self,y,p):
  self.y=np.asarray(y,dtype=int);self.p=np.asarray(p,dtype=float)
  if self.p.shape!=(len(self.y),3) or not np.isfinite(self.p).all() or np.any(self.p<0) or not np.allclose(self.p.sum(1),1,atol=1e-5):raise ValueError('Invalid probabilities')
  self.h=self.p.argmax(1);self.flat=self.y*3+self.h;self.correct=(self.y==self.h);self.conf=self.p.max(1);self.bins=np.minimum((self.conf*15).astype(int),14)
  self.ranks=[]
  for k in range(3):
   order=np.argsort(self.p[:,k],kind='stable');scores=self.p[order,k];starts=np.r_[0,np.flatnonzero(np.diff(scores))+1];self.ranks.append((order,starts,self.y[order]==k))
 def values(self,w=None):
  w=np.ones(len(self.y)) if w is None else np.asarray(w,dtype=float);n=w.sum()
  cm=np.bincount(self.flat,weights=w,minlength=9).reshape(3,3);tp=cm.diagonal();support=cm.sum(1);pred=cm.sum(0)
  pr=np.divide(tp,pred,out=np.zeros(3),where=pred>0);re=np.divide(tp,support,out=np.zeros(3),where=support>0);f=np.divide(2*pr*re,pr+re,out=np.zeros(3),where=pr+re>0)
  out=dict(accuracy=float(tp.sum()/n) if n else None,balanced_accuracy=float(re[support>0].mean()) if np.any(support>0) else None,macro_precision=float(pr.mean()),macro_recall=float(re.mean()),macro_f1=float(f.mean()))
  for k,c in enumerate(CLASSES):
   neg=n-support[k];out.update({c+'_precision':float(pr[k]),c+'_recall':float(re[k]),c+'_f1':float(f[k]),c+'_FPR':float((pred[k]-tp[k])/neg) if neg else None,c+'_support':float(support[k]),c+'_predicted_prevalence':float(pred[k]/n) if n else None})
  auc=[]
  for k,(order,starts,pos) in enumerate(self.ranks):
   wp=np.add.reduceat(w[order]*pos,starts);wn=np.add.reduceat(w[order]*(~pos),starts);den=wp.sum()*wn.sum();v=float(np.sum(wp*(np.cumsum(wn)-.5*wn))/den) if den else None
   out[CLASSES[k]+'_AUROC']=v;auc.append(v)
  out['macro_AUROC']=float(np.mean(auc)) if all(v is not None for v in auc) else None
  bn=np.bincount(self.bins,weights=w,minlength=15);bc=np.bincount(self.bins,weights=w*self.correct,minlength=15);bp=np.bincount(self.bins,weights=w*self.conf,minlength=15)
  out['ECE']=float(np.abs(bc-bp).sum()/n) if n else None
  return out
 def full(self):
  values=self.values();cm=np.bincount(self.flat,minlength=9).reshape(3,3)
  return dict(values,confusion_matrix=cm.tolist(),records=len(self.y),support=cm.sum(1).tolist(),coverage=1.,class_order=CLASSES,ECE_definition='top-label15equal-width bins [0,1], confidence1 in last bin; abs weighted correct-confidence')

_BS=None
def bs_init(y,ps,inv,clusters):
 global _BS
 _BS=([Metric(y,p) for p in ps],np.asarray(inv),clusters)
def bs_chunk(job):
 start,end,seed=job;ms,inv,clusters=_BS;result=[]
 for rep in range(start,end):
  # Each replicate has an independent registered stream: chunk/process count cannot change draws.
  rng=np.random.default_rng(np.random.SeedSequence([seed,rep]));w=np.bincount(rng.integers(clusters,size=clusters),minlength=clusters)[inv]
  vv=[m.values(w) for m in ms];result.append({k:float(np.mean([v[k] for v in vv])) if all(v[k] is not None for v in vv) else None for k in vv[0]})
 return result

def analyze(name,y,ps,patients,directory,guard,B=10000,workers=4):
 import concurrent.futures,multiprocessing as mp
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);resultfile=directory/'RESULT.json'
 identity=json_hash(dict(name=name,y=np.asarray(y).tolist(),patients=list(patients),probability_hashes=[hashlib.sha256(np.asarray(p).tobytes()).hexdigest() for p in ps],B=B,seed=20261026))
 if resultfile.exists():
  r=read(resultfile)
  if r['input_hash']!=identity:raise RuntimeError('Analysis identity changed')
  return r
 labels=np.asarray(patients);unique,inv=np.unique(labels,return_inverse=True);ms=[Metric(y,p) for p in ps];per=[m.full() for m in ms];scalar=[m.values() for m in ms]
 summary={k:dict(mean=float(np.mean([v[k] for v in scalar])),SD=float(np.std([v[k] for v in scalar],ddof=1)) if len(ps)>1 else 0.) if all(v[k] is not None for v in scalar) else dict(mean=None,SD=None) for k in scalar[0]}
 progress=read(directory/'STATE.json',dict(input_hash=identity,completed=0))
 if progress['input_hash']!=identity:raise RuntimeError('Bootstrap state identity')
 completed=progress['completed'];keys=list(scalar[0]);storage=directory/'replicates.npy'
 samples=np.lib.format.open_memmap(storage,mode='r+' if storage.exists() else 'w+',dtype='float64',shape=(B,len(keys)))
 guard()
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=bs_init,initargs=(np.asarray(y),ps,inv,len(unique))) as pool:
  # Only one wave pending. Pause occurs at committed wave boundaries, not a full analysis restart.
  while completed<B:
   guard();jobs=[(s,min(s+16,B),20261026) for s in range(completed,min(completed+16*workers,B),16)]
   futures=[pool.submit(bs_chunk,j) for j in jobs]
   for (s,e,_),future in zip(jobs,futures):
    values=future.result();samples[s:e]=[[np.nan if row[k] is None else row[k] for k in keys] for row in values]
   completed+=sum(e-s for s,e,_ in jobs);samples.flush();save(directory/'STATE.json',dict(input_hash=identity,completed=completed))
   save(ROOT/'BOOTSTRAP_PROGRESS.json',dict(time=time.time(),analysis=name,completed=completed,B=B,workers=workers,percent=100*completed/B))
 for i,k in enumerate(keys):
  a=samples[:,i];a=a[np.isfinite(a)];summary[k]['CI95']=np.quantile(a,[.025,.975]).tolist() if len(a) else None;summary[k]['valid_bootstrap_replicates']=len(a)
 r=dict(status='COMPLETE',name=name,input_hash=identity,n_seeds=len(ps),per_seed=per,summary=summary,bootstrap=dict(B=B,seed=20261026,cluster_count=len(unique),sampling='patient/record clusters with replacement; same weights across seeds; average seed metrics, not ensemble',RNG='SeedSequence([20261026,replicate_index])',CI='descriptive percentile, adaptive selection not adjusted'),time=time.time())
 save(resultfile,r);return r
