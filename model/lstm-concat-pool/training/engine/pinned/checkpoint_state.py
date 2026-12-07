"""Atomic numeric model/optimizer/RNG/cursor checkpoints; no TensorFlow import.

Caller supplies a built model, optimizer and TF-generator object. A cursor-only
commit after RNG-neutral validation reuses unchanged arrays. Temporary epoch
generations can be removed only after a run is COMPLETE with best+last retained.
"""
from pathlib import Path
import numpy as np
import os,json,pickle,random,time,hashlib,shutil,re
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
class Store:
    def __init__(self,directory,model,optimizer,rng,generator,augment_rng=None):self.augment_rng=augment_rng;self.directory=Path(directory).resolve();self.model=model;self.optimizer=optimizer;self.rng=rng;self.generator=generator
    def model_hash(self):
        h=hashlib.sha256()
        for v in self.model.variables:h.update(v.numpy().tobytes())
        return h.hexdigest()
    def _path(self,name):
        p=(self.directory/name).resolve()
        if not p.is_relative_to(self.directory):raise ValueError('Checkpoint path escapes job')
        return p
    def _atomic(self,name,data):
        p=self._path(name);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data);os.replace(tmp,p)
    def _cursor(self,generation,state,model_hash):
        name=generation+'.rng.pkl';payload=dict(augment_numpy=self.augment_rng.bit_generator.state if self.augment_rng is not None else None,numpy=self.rng.bit_generator.state,python=random.getstate(),npglobal=np.random.get_state(),tf=self.generator.state.numpy(),cursor=state,model_hash=model_hash)
        self._atomic(name,pickle.dumps(payload,protocol=pickle.HIGHEST_PROTOCOL));return name,sha(self._path(name))
    def save(self,name,state):
        if not re.fullmatch('[a-zA-Z0-9_]+',name):raise ValueError('Checkpoint name')
        if shutil.disk_usage(self.directory).free<5*1024**3:raise RuntimeError('Less than5GiB reserve for checkpoint')
        gen=f'{name}_{time.time_ns()}';arrays={**{'m'+str(i):v.numpy() for i,v in enumerate(self.model.variables)},**{'o'+str(i):v.numpy() for i,v in enumerate(self.optimizer.variables)}}
        if any(a.dtype.kind=='O' for a in arrays.values()):raise ValueError('Numeric checkpoint arrays only')
        tmp=self._path(gen+'.tmp')
        with tmp.open('wb') as f:np.savez(f,**arrays)
        path=self._path(gen+'.npz');os.replace(tmp,path);mh=self.model_hash();rn,rh=self._cursor(gen,state,mh);pointer=dict(arrays=path.name,arrays_sha256=sha(path),rng=rn,rng_sha256=rh,model_hash=mh)
        self._atomic(name+'.pointer.json',json.dumps(pointer,indent=2).encode());return pointer
    def advance_cursor(self,name,pointer,state):
        # Validation must not mutate BN, weights or seed state before cursor commit.
        if self.model_hash()!=pointer['model_hash']:raise RuntimeError('Inference mutated model/RNG before checkpoint cursor commit')
        if sha(self._path(pointer['arrays']))!=pointer['arrays_sha256']:raise RuntimeError('Array checksum before cursorcommit')
        rn,rh=self._cursor('cursor_'+str(time.time_ns()),state,pointer['model_hash']);p=dict(pointer,rng=rn,rng_sha256=rh);self._atomic(name+'.pointer.json',json.dumps(p,indent=2).encode());return p
    def restore(self,pointer):
        ap,rp=self._path(pointer['arrays']),self._path(pointer['rng'])
        if sha(ap)!=pointer['arrays_sha256'] or sha(rp)!=pointer['rng_sha256']:raise RuntimeError('Checkpoint checksum')
        with np.load(ap,allow_pickle=False) as a:
            if len(a)!=len(self.model.variables)+len(self.optimizer.variables):raise RuntimeError('Checkpoint variablecount')
            for i,v in enumerate(self.model.variables):v.assign(a['m'+str(i)])
            for i,v in enumerate(self.optimizer.variables):v.assign(a['o'+str(i)])
        rs=pickle.loads(rp.read_bytes());
        if self.augment_rng is not None:self.augment_rng.bit_generator.state=rs['augment_numpy']
        self.rng.bit_generator.state=rs['numpy'];random.setstate(rs['python']);np.random.set_state(rs['npglobal']);self.generator.state.assign(rs['tf'])
        if self.model_hash()!=pointer['model_hash']:raise RuntimeError('Restored model mismatch')
        return rs['cursor']
    def prune_uncommitted(self,pointers):
        """Keep every committed epoch plus current durable state; bound mid-epoch IO."""
        keep={p[k] for p in pointers if p for k in ['arrays','rng']};removed=[]
        for path in self.directory.iterdir():
            if re.fullmatch(r'last_[0-9]+\.(npz|rng\.pkl)',path.name) and path.name not in keep:
                target=self._path(path.name);removed.append(dict(name=target.name,sha256=sha(target)));target.unlink()
        if removed:
            with self._path('UNCOMMITTED_GENERATIONS_PRUNED.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=time.time(),reason='No committed epoch/best/current pointer references generation',files=removed))+'\n')
    def finish_retention(self,pointers):
        """Only called after COMPLETE: retain exact selected+last numeric generations."""
        keep={p[k] for p in pointers for k in ['arrays','rng']};removed=[]
        for path in self.directory.iterdir():
            if re.fullmatch(r'(last|cursor)_[0-9]+\.(npz|rng\.pkl)',path.name) and path.name not in keep:
                target=self._path(path.name);removed.append(dict(name=target.name,sha256=sha(target),reason='temporary_epoch_generation_after_COMPLETE_best_last_retained'));target.unlink()
        self._atomic('TEMPORARY_GENERATIONS_REMOVED.json',json.dumps(removed,indent=2).encode())
