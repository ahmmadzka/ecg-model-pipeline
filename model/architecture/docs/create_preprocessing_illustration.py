"""One read-only source waveform illustration; never trains a model."""
from pathlib import Path
import json,hashlib,os
import numpy as np
from scipy.signal import resample_poly
import wfdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

main=Path(__file__).resolve().parents[1]
data=Path(os.environ.get('ECG_DATA_ROOT',main/'datasets'))
cache=Path(os.environ.get('ECG_CACHE_ROOT',data/'processed' if os.environ.get('ECG_DATA_ROOT') else data))
cohort=json.loads((cache/'COHORT.json').read_text())
r=next(r for r in cohort if r['dataset']=='ptbxl' and str(r['record_id'])=='3')
header=data/'raw'/r['header_path'].removeprefix('@RAW/')
wave=data/'raw'/r['waveform_path'].removeprefix('@RAW/')
assert hashlib.sha256(wave.read_bytes()).hexdigest()==r['waveform_sha256']
rec=wfdb.rdrecord(str(header.with_suffix('')),channel_names=['I'])
assert rec.fs==500 and rec.units==['mV']
x=np.asarray(rec.p_signal[:,0],dtype=np.float64)
y=resample_poly(x,1,5,window=('kaiser',5.),padtype='constant',cval=0.)
ref=np.load(cache/'physical.npy',mmap_mode='r')[r['offset']:r['offset']+r['length'],0]
assert len(x)==5000 and len(y)==1000 and np.allclose(y,ref,atol=1e-10,rtol=1e-10)
recipe_path=Path(os.environ.get('ECG_RECIPE_PATH',cache/'TRAINING_RECIPE.json'))
stats=json.loads(recipe_path.read_text())['statistics']
z=((y-stats['mean_mV'])/stats['population_std_mV']).astype('float32')
plt.rcParams.update({'font.size':10})
fig,axes=plt.subplots(3,1,figsize=(9.5,7.3),layout='constrained')
for ax,a,rate,title,ylabel,color in zip(axes,[x,y,z],[500,100,100],
 ['1. Lead I native: 5.000 sampel / 500 Hz',
  '2. FIR resampling 1/5: 1.000 sampel / 100 Hz',
  '3. Normalisasi statistik source -> float32 (tanpa augmentasi ilustrasi)'],
 ['mV','mV','Nilai ternormalisasi'],['#516d7a','#187e8a','#a75931']):
 ax.plot(np.arange(len(a))/rate,a,lw=.8,color=color)
 ax.set(title=title,ylabel=ylabel,xlim=(0,10));ax.grid(alpha=.18)
axes[-1].set_xlabel('Waktu relatif (detik)')
fig.suptitle('Contoh satu record source PTB-XL ID 3 | Bukan uji seluruh cohort',fontsize=12)
dest=Path(os.environ['ECG_OUTPUT_ROOT'])/'illustration/figures' if os.environ.get('ECG_OUTPUT_ROOT') else main/'docs/figures'
dest.mkdir(parents=True,exist_ok=True)
fig.savefig(dest/'PREPROCESS_EXAMPLE.png',dpi=160)
receipt={'record_id':'3','dataset':'ptbxl','raw_path':r['waveform_path'],
 'raw_sha256':r['waveform_sha256'],'native_samples':len(x),'native_fs':500,
 'processed_samples':len(y),'processed_fs':100,'ratio':'1/5',
 'maxabs_vs_frozen_cache':float(np.max(abs(ref-y))),
 'source_normalization':{k:stats[k] for k in ('mean_mV','population_std_mV','class_weights')},'augmentation_in_illustration':False,'model_training':False,
 'interpretation':'One source waveform illustration; full rebuild acceptance remains separate'}
(dest/'PREPROCESS_EXAMPLE_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
print('Illustration and source/cache parity:',dest)
