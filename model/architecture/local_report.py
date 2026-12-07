"""Audit sealed predictions and publish run-level and seed-aggregated results."""
import csv
import os
import statistics
from pathlib import Path
import numpy as np
from common import ARCH_STUDY, CLASSES, ROOT, directory, read, save, sha
from metrics import Metric

def distribution(values):
    if not values:
        raise ValueError('Missing latency samples')
    return dict(median=float(np.median(values)),p95=float(np.quantile(values,.95)))

def run(guard):
    results=[]
    inventory={}
    for name in ARCH_STUDY['models']:
        for seed in ARCH_STUDY['seeds']:
            run=directory(name,seed)
            fit=read(run/'RESULT.json')
            ck=fit['checkpoints']['macro_f1']
            package=run/'tflite'
            accepted=read(package/'ACCEPTED.json')
            assert accepted['validation_records']==773 and accepted['maxabs']<=.005 and accepted['agreement']>=.995
            assert sha(package/'model.tflite')==accepted['sha256'] and sha(package/'model.zip')==accepted['zip']
            assert ck['sha256']==accepted['checkpoint_sha256']
            for path in (run/'RESULT.json',run/'HISTORY.json',run/ck['file'],run/ck['validation_pred_file'],
                         package/'model.tflite',package/'ACCEPTED.json',package/'PARITY.json'):
                inventory[str(path.relative_to(ROOT))]=sha(path)
            for dataset,n in ARCH_STUDY['coverage'].items():
                guard()
                phone=ROOT/'phone'/f'd23_local1122_{name}_s{seed}_{dataset}'
                ps=read(phone/'COMPLETE.json')
                dsmeta=read(ROOT/'datasets'/dataset/'dataset_metadata.json')
                data=phone/ps['result']
                assert n==ps['records'] and sha(data)==ps['result_sha256']
                assert ps['dataset_sha']==dsmeta['sha256'] and ps['model_sha']==accepted['sha256']
                result=read(data)
                prediction=run/f'PRED_macro_f1_{dataset}.npz'
                for path in (prediction,prediction.with_suffix('.json'),data,phone/'COMPLETE.json'):
                    inventory[str(path.relative_to(ROOT))]=sha(path)
                with np.load(prediction,allow_pickle=False) as z:
                    mask=z['primary']
                    ids=z['record_ids'][mask].astype(str)
                    labels=z['labels'][mask]
                    probabilities=z['probabilities'][mask]
                rows=result['classification']['predictions']
                mapping={r['record_id']:r for r in rows}
                assert len(ids)==n and len(rows)==n and set(ids)==set(mapping)
                mapped=[mapping[i] for i in ids]
                assert np.array_equal(labels,[CLASSES.index(r['true_label']) for r in mapped])
                p=np.asarray([r['probabilities'] for r in mapped])
                agreement=float(np.mean(p.argmax(1)==probabilities.argmax(1)))
                delta=float(np.max(np.abs(p-probabilities)))
                parity=dict(argmax_agreement=agreement,maxabs=delta,coverage=n,pass_limits=delta<=.005 and agreement>=.995)
                save(phone/'TARGET_PARITY.json',parity)
                assert parity['pass_limits'], f'Target runtime discrepancy {name} {seed} {dataset}: {parity}'
                details=result['measurement_details']
                memory=[m.get('pss_mib',m.get('pssMiB')) for m in details['resource_samples']]
                r=dict(model=name,seed=seed,dataset=dataset,n=n,epoch=ck['epoch'],parameters=fit['parameter_count'],
                       validation_f1=ck['validation']['macro_f1'],tflite_bytes=(package/'model.tflite').stat().st_size,
                       minutes=fit['active_seconds']/60,parity=parity,keras=Metric(labels,probabilities).full(),
                       tflite=Metric(labels,p).full(),invoke_ms=distribution(details['invoke_only_ms']),
                       record_ms=distribution(details['record_processing_ms']),
                       phone_memory_peak_mib=max((x for x in memory if isinstance(x,(int,float))),default=None),
                       runtime=details['native_runtime_version'])
                results.append(r)
    assert len(results)==90
    save(ROOT/'FINAL_RESULTS.json',results)
    with (ROOT/'FINAL_RESULTS.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['model','seed','dataset','n','epoch','parameters','validation_f1','keras_accuracy','keras_BA','keras_f1',
                         'phone_accuracy','phone_BA','phone_f1','record_ms_median','record_ms_p95','invoke_ms_median',
                         'invoke_ms_p95','phone_pss_peak_mib','tflite_bytes','train_minutes'])
        for r in results:
            writer.writerow([r[k] for k in ('model','seed','dataset','n','epoch','parameters','validation_f1')]+
                [r[b][k] for b in ('keras','tflite') for k in ('accuracy','balanced_accuracy','macro_f1')]+
                [r[t][k] for t in ('record_ms','invoke_ms') for k in ('median','p95')]+
                [r[k] for k in ('phone_memory_peak_mib','tflite_bytes','minutes')])
    lines=['# Enam arsitektur ECG pada lima seed', '',
           '30 training baru, 90 evaluasi Keras, 30 konversi FP32, dan 90 sesi TFLite fisik.', '',
           '| Model | Dataset | F1 Keras (%) | F1 HP (%) | Akurasi HP (%) | BA HP (%) | Record median / p95 (ms) |',
           '|---|---|---:|---:|---:|---:|---:|']
    for name in ARCH_STUDY['models']:
        for dataset in ARCH_STUDY['coverage']:
            group=[r for r in results if r['model']==name and r['dataset']==dataset]
            assert len(group)==5
            def mean_sd(backend,key):
                values=[r[backend][key]*100 for r in group]
                return f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}'
            latency=[statistics.mean(r['record_ms'][key] for r in group) for key in ('median','p95')]
            values=[mean_sd(backend,key) for backend,key in
                    [('keras','macro_f1'),('tflite','macro_f1'),('tflite','accuracy'),('tflite','balanced_accuracy')]]
            lines.append(f"| {name} | {dataset} | "+' | '.join(values)+f" | {latency[0]:.1f} / {latency[1]:.1f} |")
    lines += ['', 'Rerata dan SD memakai lima model individual. Angka latensi merupakan rerata median dan p95 antarseed.',
              '', 'MobileNet α 0,35 dan α 0,50 menguji pengaruh lebar kanal. LSTM 2×560, 3×432, dan 4×366 menguji pembagian kapasitas antara lebar dan kedalaman. Rincian berpasangan, metrik per kelas, serta confusion matrix tersedia di FINAL_RESULTS.json.',
              '', 'SPH dan CPSC telah terpapar pada eksperimen adaptif sebelumnya. Bukti perangkat berasal dari satu HP fisik dan input yang telah diproses.']
    report=ROOT/'FINAL_REPORT.md'
    tmp=report.with_suffix('.writing')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.replace(tmp,report)
    for file in ('FINAL_REPORT.md','FINAL_RESULTS.json','FINAL_RESULTS.csv','ADMISSION_LEDGER.jsonl','PREFLIGHT.json','INPUTS.json','KERAS_AUDIT.json'):
        inventory[file]=sha(ROOT/file)
    save(ROOT/'FINAL_MANIFEST.json',dict(status='PASS',runs=30,keras=90,conversion=30,phone=90,files=inventory))
