"""Exercise the installed, signed Android instrumentation over ADB."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid
from local_paths import DATASETS, ROOT, PLAN, read, run_dir, save, sha

ADB=Path(os.environ['LOCALAPPDATA'])/'Android/Sdk/platform-tools/adb.exe'
SERIAL='RR8W6030TDN'
REMOTE='/sdcard/Android/data/id.ac.ecg.mobileedge/files/d23_phone_targets_20261105'
RUNNER='id.ac.ecg.mobileedge.test/androidx.test.runner.AndroidJUnitRunner'
CLASS='id.ac.ecg.mobileedge.test.D23CampaignTest'
LOCK=threading.Lock()

class DeviceWait(Exception):
    pass

class AttemptError(Exception):
    pass

def call(*args,timeout=20,check=True):
    result=subprocess.run([str(ADB),'-s',SERIAL,*map(str,args)],capture_output=True,encoding='utf-8',
                          errors='replace',timeout=timeout,creationflags=subprocess.CREATE_NO_WINDOW)
    if check and result.returncode:
        raise DeviceWait((result.stderr+result.stdout).strip()[-600:])
    return result.stdout.strip()

def put(path, relative):
    dest=f'{REMOTE}/{relative}'
    call('push',path,dest+'.local1122_upload',timeout=300)
    call('shell','mv',dest+'.local1122_upload',dest)

def disk_file(relative,path):
    try:
        call('pull',f'{REMOTE}/{relative}',path,timeout=120)
        return read(path)
    except DeviceWait:
        return None

def ping():
    if call('get-state')!='device':
        raise DeviceWait('Unlock the phone and authorize USB debugging')
    if RUNNER not in call('shell','pm','list','instrumentation'):
        raise DeviceWait('Installed Android test runner unavailable')

def status():
    ping()
    battery=call('shell','dumpsys','battery')
    state=call('shell','dumpsys','thermalservice')
    t=re.search(r'^\s*temperature:\s*(\d+)',battery,re.M)
    level=re.search(r'Thermal Status:\s*(\d+)',state)
    usb=re.search(r'^\s*USB powered:\s*true',battery,re.M)
    if not t or not level:
        raise DeviceWait('Phone temperature telemetry unavailable')
    return dict(C=int(t[1])/10,thermal=int(level[1]),usb=bool(usb),time=time.time())

def wait_cool(stop, stable_seconds=120, max_battery_c=38, max_thermal=1):
    began=None
    while not stop.is_set():
        try:
            info=status()
            save(ROOT/'PHONE_RESOURCE.json',info)
            if info['C']<=max_battery_c and info['thermal']<=max_thermal and info['usb']:
                began=began or time.monotonic()
                elapsed=time.monotonic()-began
                if elapsed>=stable_seconds:
                    return info
                reason=f'Waiting for {stable_seconds} safe seconds'
            else:
                began=None
                reason='Phone temperature or USB power outside limits'
        except (DeviceWait,subprocess.TimeoutExpired) as exc:
            began=None
            reason=str(exc)
        save(ROOT/'PHONE_WORK.json',dict(status='WAITING',reason=reason,time=time.time()))
        stop.wait(min(5, stable_seconds/5))
    raise DeviceWait('Controller is stopping')

def no_active_instrumentation():
    output=call('shell','dumpsys','activity')
    if re.search(r'ActiveInstrumentation\{[^\n]*(mobileedge|AndroidJUnitRunner)',output):
        raise DeviceWait('Waiting for previously launched Android instrumentation')

def initialize():
    ping()
    no_active_instrumentation()
    call('shell','mkdir','-p',*(f'{REMOTE}/{folder}' for folder in ('packages','jobs','evidence','references')))
    receipt=ROOT/'PHONE_PREFLIGHT.json'
    if not receipt.exists():
        save(receipt,dict(status='CONNECTED',serial=SERIAL,model=call('shell','getprop','ro.product.model'),
                          build=call('shell','getprop','ro.build.fingerprint')))
    free=call('shell','df','-k',REMOTE).splitlines()[-1].split()
    if int(free[3])<512*1024:
        raise DeviceWait('Free at least 512 MiB on the phone')

def instrument(method,attempt,stop,job=None):
    argv=[str(ADB),'-s',SERIAL,'shell','am','instrument','-w','-r','-e','class',CLASS+'#'+method]
    if job:
        argv+=['-e','job',job]
    argv+=[RUNNER]
    beat=attempt/'heartbeat.txt'
    with (attempt/'instrument.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while proc.poll() is None:
                beat.write_text(str(int(time.time()*1000)),encoding='ascii')
                try:
                    put(beat,'heartbeat.txt')
                    if job:
                        output=call('shell','cat',f'{REMOTE}/evidence/{job}/PROGRESS.json',check=False)
                        if output.startswith('{'):
                            save(ROOT/'PHONE_WORK.json',dict(status='RUNNING',job=job,progress=json.loads(output),time=time.time()))
                except (DeviceWait,subprocess.TimeoutExpired,ValueError,PermissionError):
                    pass
                if stop.wait(5):
                    raise DeviceWait('Controller is stopping')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    log=(attempt/'instrument.log').read_text(encoding='utf-8',errors='replace')
    return proc.returncode==0 and 'OK (' in log and 'FAILURES!!!' not in log and 'INSTRUMENTATION_FAILED' not in log

def execute(name,seed,dataset,stop,fixture=False):
    source=ROOT/'smoke'/name if fixture else run_dir(name,seed)/'tflite'
    data=DATASETS/dataset
    model=read(source/'model_metadata.json')
    dm=read(data/'dataset_metadata.json')
    key=f'{model["model_id"]}_{dataset}'
    folder=ROOT/'phone'/key
    complete=folder/'COMPLETE.json'
    if complete.exists():
        receipt=read(complete)
        assert receipt['model_sha']==model['sha256'] and receipt['dataset_sha']==dm['sha256']
        assert sha(folder/receipt['result'])==receipt['result_sha256']
        return
    folder.mkdir(parents=True,exist_ok=True)
    previous=sorted(folder.glob('*/STARTED.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    if previous:
        old=previous[0].parent
        no_active_instrumentation()
        old_id=old.name
        result=disk_file(f'evidence/{old_id}/run_result.json',old/'result.json')
        seal=disk_file(f'evidence/{old_id}/COMPLETE.json',old/'android.json')
        if result and seal:
            seal_job(folder,old,result,seal,name,seed,dataset,model,dm)
            return
    attempt_id=key+'_'+uuid.uuid4().hex[:8]
    attempt=folder/attempt_id
    attempt.mkdir(parents=True)
    save(attempt/'STARTED.json',dict(id=attempt_id,model=model['model_id'],dataset=dataset,time=time.time()))
    with LOCK:
        initialize()
        wait_cool(stop)
        no_active_instrumentation()
        # The Android import harness scans this directory. Stage only this pair and
        # remove only our own incoming files after verified import.
        for p,remote in [(source/'model.zip',f'packages/model_{model["model_id"]}.zip'),
                         (data/'dataset.zip',f'packages/dataset_{dm["dataset_id"]}.zip')]:
            put(p,remote)
        if not instrument('importInputs',attempt,stop):
            raise AttemptError('Phone package import failed')
        imported= disk_file('IMPORT_RECEIPT.json',attempt/'IMPORT_RECEIPT.json')
        if not imported or model['model_id'] not in imported['models'] or dm['dataset_id'] not in imported['datasets']:
            raise AttemptError('Phone import did not acknowledge both input IDs')
        call('shell','rm','-f',f'{REMOTE}/packages/model_{model["model_id"]}.zip',
             f'{REMOTE}/packages/dataset_{dm["dataset_id"]}.zip')
        spec=dict(id=attempt_id,model=model['model_id'],dataset=dm['dataset_id'],purpose='profile',threads=4)
        save(attempt/'job.json',spec)
        put(attempt/'job.json',f'jobs/{attempt_id}.json')
        # The installed harness checks this heartbeat only while its flag is active.
        flag=call('shell','cat',REMOTE+'/campaign_active.json',check=False)
        save(attempt/'flag.json',dict(active=True))
        beat=attempt/'heartbeat.txt'
        beat.write_text(str(int(time.time()*1000)),encoding='ascii')
        put(beat,'heartbeat.txt')
        put(attempt/'flag.json','campaign_active.json')
        try:
            instrument('executeJob',attempt,stop,job=attempt_id)
        finally:
            try:
                if flag.startswith('{'):
                    (attempt/'flag_original.json').write_text(flag,encoding='utf-8')
                    put(attempt/'flag_original.json','campaign_active.json')
                else:
                    call('shell','rm','-f',REMOTE+'/campaign_active.json')
            except (DeviceWait,subprocess.TimeoutExpired) as exc:
                save(attempt/'FLAG_RESTORE_PENDING.json',dict(original=flag,error=str(exc)))
        result=disk_file(f'evidence/{attempt_id}/run_result.json',attempt/'result.json')
        seal=disk_file(f'evidence/{attempt_id}/COMPLETE.json',attempt/'android.json')
        for filename in ('ERROR.json','PROGRESS.json'):
            disk_file(f'evidence/{attempt_id}/{filename}',attempt/filename)
    if not result or not seal:
        reason=(result or {}).get('stop_reason') or read(attempt/'ERROR.json',{}).get('error','No sealed Android result')
        raise AttemptError(str(reason))
    seal_job(folder,attempt,result,seal,name,seed,dataset,model,dm)

def seal_job(folder,attempt,result,seal,name,seed,dataset,model,dm):
    n=dm['n_samples']
    cls=result['classification']
    detail=result['measurement_details']
    rows=cls['predictions']
    if (result['status']!='COMPLETED' or cls['records']!=n or cls['coverage']!=1 or
        len(rows)!=n or len({r['record_id'] for r in rows})!=n or
        detail['warmup_inferences']!=50 or result['config']['threads']!=4 or
        seal['model_hash']!=model['sha256'] or seal['dataset_hash']!=dm['sha256']):
        raise ValueError('Device coverage or identity differs')
    relative=str((attempt/'result.json').relative_to(folder))
    assert seal['job_id']==attempt.name and result['model_id']==model['model_id'] and result['dataset_id']==dm['dataset_id']
    save(folder/'COMPLETE.json',dict(status='COMPLETE',records=n,model_sha=model['sha256'],dataset_sha=dm['sha256'],
         result=relative,result_sha256=sha(folder/relative),name=name,seed=seed,dataset=dataset,time=time.time()))
