"""Fixed signal recipe; separate order and augmentation RNGs in caller."""
from common import *
import numpy as np
from pinned.signal_operations import windows,augment,normalize
STATS=None
def preprocess(x,c,rng=None,return_zeros=False):
 from recipes import recipe
 stats=recipe(c)['statistics']
 out=[];zeros=0
 for a in x:
  a=np.asarray(a,dtype='float64').reshape(-1)
  if len(a)!=1000:raise ValueError('Ten-second windows required')
  if rng is not None and c['augmentation']=='waveform_augmentation':a,_=augment(a,rng)
  z,zero=normalize(a,c['normalization'],stats);zeros+=int(zero);out.append(z[:,None])
 z=np.asarray(out,dtype='float32')
 return (z,zeros) if return_zeros else z
class Rule:
 def __init__(self,key):self.key=key;self.best=None;self.reference=None;self.stale=0;self.history=[]
 def update(self,epoch,m):
  from decimal import Decimal
  a=Decimal(str(m[self.key]));tol=Decimal('0.0001');before=self.best
  self.history.append(dict(epoch=epoch,score=float(a),loss=m['CE']))
  if self.key=='CE':
   mn=min(Decimal(str(h['score'])) for h in self.history)
   self.best=min((h for h in self.history if Decimal(str(h['score']))-mn<tol),key=lambda h:h['epoch'])
   if self.reference is None or self.reference-a>tol:self.reference=a;self.stale=0
   else:self.stale+=1
   return before is None or self.best['epoch']!=before['epoch'],self.stale>=10
  mx=max(Decimal(str(h['score'])) for h in self.history)
  self.best=min((h for h in self.history if mx-Decimal(str(h['score']))<tol),key=lambda h:(h['loss'],h['epoch']))
  if self.reference is None or a-self.reference>tol:self.reference=a;self.stale=0
  else:self.stale+=1
  return before is None or self.best['epoch']!=before['epoch'],self.stale>=10
