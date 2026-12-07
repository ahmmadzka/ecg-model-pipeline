"""Read-only physical source and the unchanged primary/family evaluators."""
from common import *
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=1)
def cohort():
    value=read(COHORT)
    if not value:raise RuntimeError('prepared cohort has not been prepared')
    return value

@lru_cache(maxsize=1)
def physical():return np.load(CACHE/'physical.npy',mmap_mode='r')

def dataset(ds,split=None,projection='family'):
    if projection not in ('primary','family'):raise ValueError('Unknown evaluation projection')
    rr=[r for r in cohort() if r['dataset']==ds and (split is None or r['split']==split)
        and (projection=='family' or r['primary'])]
    return physical(),rr

def train_arrays(c,split):
    if split not in ('train','validation'):raise PermissionError('Training may read only folds1-8/9')
    if split=='train':
        from recipes import recipe
        rr=recipe(c)['records']
    else:_,rr=dataset('ptbxl','validation','primary')
    allowed=set(range(1,9)) if split=='train' else {9}
    if any(r['dataset']!='ptbxl' or r['split']!=split or int(r['fold']) not in allowed
           or int(r['length'])!=1000 for r in rr):raise RuntimeError('Forbidden source split/window')
    xx=physical()
    return np.asarray([xx[int(r['offset']):int(r['offset'])+1000,0] for r in rr]),np.asarray([r['class_index'] for r in rr],dtype=np.int64),rr
