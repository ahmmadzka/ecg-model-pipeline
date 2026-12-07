from common import *
import numpy as np
def run(session):
 if not re.fullmatch(r'[A-Za-z0-9_-]+',session):raise ValueError('Invalid session')
 dest=Path(os.environ.get('ECG_OUTPUT_ROOT',str(MAIN/'results')))/session;rows=[]
 runpath=dest/'runs'
 for d in runpath.glob('*'):
  result=read(d/'RESULT.json',{})
  for p in d.glob('PRED_*_METRICS.json'):
   m=read(p)['primary'];rows.append(dict(model=result['config']['architecture'],runtime='Keras',seed=result['seed'],dataset=p.name.split('_')[-2],**m))
  for p in d.glob('TFLITE_*.json'):
   report=read(p)
   if not report or report.get('status')!='SEALED':continue
   ds=p.stem.removeprefix('TFLITE_')
   if ds not in ('ptbxl','sph','cpsc2018'):continue
   rows.append(dict(model=result['config']['architecture']+' / TFLite',runtime='TFLite',seed=result['seed'],dataset=ds,**report['primary']))
 if not rows:raise RuntimeError('No completed evaluation results')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 dest.mkdir(parents=True,exist_ok=True)
 # Keep distinct recipes distinct; never average different scientific arms together.
 for model in {r['model'] for r in rows}:
  group=[r for r in rows if r['model']==model];recipes={r.get('recipe','') for r in group}
  if len(recipes)>1:
   for r in group:r['model']=model+'/'+r.get('recipe','')
 keys=['model','runtime','recipe','seed','dataset','records','coverage','accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','macro_AUROC','ECE']
 with (dest/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 summary=[]
 for ds in ['ptbxl','sph','cpsc2018']:
  models=sorted({r['model'] for r in rows if r['dataset']==ds});fig,ax=plt.subplots(figsize=(max(8,len(models)*1.4),5.5));means=[];sds=[]
  for m in models:
   rr=[r for r in rows if r['dataset']==ds and r['model']==m];v=np.array([r['macro_f1'] for r in rr])*100;means.append(v.mean());sds.append(v.std(ddof=1) if len(v)>1 else 0)
   summary.append(dict(dataset=ds,model=m,n=len(v),mean_macro_f1_percent=float(v.mean()),SD_pp=float(sds[-1])))
   if all('confusion_matrix' in r for r in rr):
    cm=np.mean([r['confusion_matrix'] for r in rr],axis=0);f,a=plt.subplots();im=a.imshow(cm,cmap='Blues');f.colorbar(im,ax=a);a.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=f'{m} {ds}: mean counts')
    for i in range(3):
     for j in range(3):a.text(j,i,f'{cm[i,j]:.1f}',ha='center',color='red')
    safe=re.sub(r'[^A-Za-z0-9_-]','_',m);f.tight_layout();f.savefig(dest/f'confusion_{ds}_{safe}.png',dpi=160);plt.close(f)
  ax.bar(models,means,yerr=sds,capsize=5);ax.set(ylabel='Macro-F1 (%) mean Â± seed SD',ylim=(0,100),title=ds)
  if len(models)>3:
   for label in ax.get_xticklabels():label.set_rotation(45);label.set_ha('right');label.set_fontsize(8)
  fig.tight_layout();fig.savefig(dest/f'f1_{ds}.png',dpi=160);plt.close(fig)
 save(dest/'summary.json',summary);save(dest/'all_metrics.json',rows)
 import html
 headings=['Dataset','Model/runtime','n seed','Mean F1 (%)','SD (pp)'];table=[]
 for r in summary:table.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['dataset'],r['model'],r['n'],round(r['mean_macro_f1_percent'],4),round(r['SD_pp'],4)])+'</tr>')
 figures=''.join('<figure><img style="max-width:100%" src="'+p.name+'"><figcaption>'+html.escape(p.stem)+'</figcaption></figure>' for p in sorted(dest.glob('f1_*.png')))
 (dest/'REPORT.html').write_text('<!doctype html><html lang="id"><meta charset="utf-8"><title>Klasifikasi ECG '+html.escape(session)+'</title><style>body{font:16px sans-serif;max-width:1100px;margin:40px auto}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #bbb}</style><h1>Reproduksi klasifikasi ECG - '+html.escape(session)+'</h1><p>Metrik utama per record; mean/SD model individual, bukan ensemble. PTB-XL internal; SPH/CPSC eksternal yang sebelumnya telah digunakan adaptif. Bukan validasi target buta atau bukti klinis.</p><table><tr>'+''.join('<th>'+h+'</th>' for h in headings)+'</tr>'+''.join(table)+'</table>'+figures+'<p>Rincian seluruh metrik: metrics.csv dan all_metrics.json. CI sampling: folder BOOTSTRAP; pisahkan dari SD seed. Status penerimaan penelitian: FINAL_VERIFICATION.json.</p></html>',encoding='utf8')
 print('PASS: CSV, JSON, HTML and figures:',dest)
