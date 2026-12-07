"""Finite source-only sampling laws; importing performs no preparation or training."""
import hashlib
import numpy as np

WINDOWS=6560
REPEAT_CAP=2

def largest_remainder(weights,total):
    w=np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Invalid quota weights')
    raw=w/w.sum()*int(total);out=np.floor(raw).astype(np.int64)
    left=int(total)-int(out.sum())
    order=np.lexsort((np.arange(len(w)),-(raw-out)))
    out[order[:left]]+=1
    return out

def waterfill(weights,total,cap=REPEAT_CAP):
    """Unique capped proportional law on positive support, without target statistics."""
    w=np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all() or (w<0).any() or total<0:
        raise ValueError('Invalid waterfill input')
    positive=w>0
    if total>cap*int(positive.sum())+1e-10:
        raise ValueError('Insufficient positive-support capacity')
    out=np.zeros(len(w),dtype=np.float64)
    if not total:return out
    active=positive.copy();remaining=float(total)
    while active.any():
        scaled=w[active]*(remaining/w[active].sum())
        saturated=scaled>=cap
        ix=np.flatnonzero(active)
        if not saturated.any():out[ix]=scaled;break
        hit=ix[saturated];out[hit]=cap;remaining-=cap*len(hit);active[hit]=False
        if remaining<1e-10:break
    if abs(out.sum()-total)>1e-8 or out.max(initial=0)>cap+1e-10:
        raise RuntimeError('Waterfill conservation failure')
    return out

def _uniform(out,indices,quota):
    if quota and not len(indices):raise ValueError('Empty subgroup with positive quota')
    if quota>REPEAT_CAP*len(indices):raise ValueError('Subgroup repeat capacity exceeded')
    if len(indices):out[indices]=float(quota)/len(indices)

def _context(out,indices,records,quota):
    pure=np.asarray([i for i in indices if not records[i].get('codiagnoses')],dtype=int)
    co=np.asarray([i for i in indices if records[i].get('codiagnoses')],dtype=int)
    q0=min(int(quota)//2,REPEAT_CAP*len(pure))
    # A zero-size complementary group must still be representable without inference.
    q0=max(q0,int(quota)-REPEAT_CAP*len(co))
    _uniform(out,pure,q0);_uniform(out,co,int(quota)-q0)

def policy_exposures(records,subtype='T0',context='C0'):
    if subtype not in ('T0','T11','T12','T23') or context not in ('C0','CI','CE','CP'):
        raise ValueError('Unregistered sampling operator')
    y=np.asarray([r['class_index'] for r in records],dtype=int)
    counts=np.bincount(y,minlength=3);quotas=largest_remainder(counts,WINDOWS)
    out=np.zeros(len(records),dtype=float)
    for c in (0,1):_uniform(out,np.flatnonzero(y==c),int(quotas[c]))
    rr=np.flatnonzero(y==2);qr=int(quotas[2])
    if context=='CP':
        if subtype!='T0':raise ValueError('Pooled context does not combine with subtype operator')
        _context(out,rr,records,qr)
    else:
        complete=np.asarray([i for i in rr if records[i]['subtype']=='complete'],dtype=int)
        incomplete=np.asarray([i for i in rr if records[i]['subtype']=='incomplete'],dtype=int)
        if len(complete)+len(incomplete)!=len(rr):raise ValueError('Unexpected source RBBB subtype')
        weights=[len(complete),len(incomplete)] if subtype=='T0' else {'T11':[1,1],'T12':[1,2],'T23':[2,3]}[subtype]
        qq=largest_remainder(weights,qr)
        for name,ix,q in zip(('complete','incomplete'),(complete,incomplete),qq):
            if context=='CE' or context=='CI' and name=='incomplete':_context(out,ix,records,int(q))
            else:_uniform(out,ix,int(q))
    if abs(out.sum()-WINDOWS)>1e-8 or out.max()>2+1e-12 or (out<=0).any():
        raise RuntimeError('Invalid source exposure law')
    return out,quotas.tolist()

def _stream_seed(seed,tag):
    digest=hashlib.sha256(str(tag).encode()).digest()
    return np.random.SeedSequence([int(seed),22430,int.from_bytes(digest[:4],'little')])

def counts_for_epoch(expected,seed,epoch,groups=None,tag='source'):
    """Systematic dependent rounding with a rotating seed-specific record queue.

    Each class conserves its integer quota. A seed-specific uniform phase plus an
    irrational epoch rotation retains unbiased counts and rotates fractional exposure.
    No shuffle or augmentation RNG is consumed. Epoch is zero-based.
    """
    if int(epoch)!=epoch or epoch<0:raise ValueError('Epoch must be a nonnegative integer')
    x=np.asarray(expected,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all() or (x<0).any() or (x>2+1e-10).any():
        raise ValueError('Invalid expected exposure')
    if groups is None:groups=np.zeros(len(x),dtype=int)
    groups=np.asarray(groups)
    if len(groups)!=len(x):raise ValueError('Rounding groups length mismatch')
    rng=np.random.default_rng(_stream_seed(seed,tag));out=np.zeros(len(x),dtype=np.int64)
    for group in sorted(set(groups.tolist())):
        ix=np.flatnonzero(groups==group);target=int(round(float(x[ix].sum())))
        if abs(float(x[ix].sum())-target)>1e-7:raise ValueError('Noninteger group quota')
        queue=rng.permutation(ix);queue=np.roll(queue,-int(epoch)%max(1,len(queue)))
        z=np.clip(x[queue],0,2);base=np.floor(z+1e-12).astype(np.int64)
        frac=np.maximum(z-base,0);need=target-int(base.sum())
        if need:
            # The random origin is uniform for each seed; rotation changes each epoch.
            u=(float(rng.random())+int(epoch)*((5**.5-1)/2))%1
            cuts=np.cumsum(frac);cuts[-1]=float(need)
            picks=np.searchsorted(cuts,u+np.arange(need),side='right')
            np.add.at(base,picks,1)
        out[queue]=base
    if out.sum()!=round(x.sum()) or out.max(initial=0)>2 or out.min(initial=0)<0:
        raise RuntimeError('Dependent rounding conservation failure')
    return out

def indices_for_epoch(expected,seed,epoch,groups=None,tag='source'):
    counts=counts_for_epoch(expected,seed,epoch,groups,tag)
    return np.repeat(np.arange(len(counts),dtype=np.int64),counts)

def epoch_indices(c,seed,epoch):
    from recipes import recipe
    d=recipe(c)
    ix=indices_for_epoch(d['expected_exposures'],seed,epoch,
        [r['class_index'] for r in d['records']],d.get('sampling_stream_identity',d['effective_identity']))
    if len(ix)!=WINDOWS:raise RuntimeError('Virtual epoch size changed')
    return ix
