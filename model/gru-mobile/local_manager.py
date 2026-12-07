"""Local Windows supervisor. GPU, CPU, and physical Android run independently."""
import argparse
import ctypes
from datetime import datetime
from pathlib import Path
import msvcrt
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import psutil
from local_paths import ART, DATA, DATA_OWNER, DATASETS, FROZEN, HERE, JOBS, PARENT, PLAN, ROOT, read, run_dir, save, sha
import local_phone as phone

DISTRO='Ubuntu-22.04'
RAM_CAP=9_000_000_000
GIB=1024**3
STOP=threading.Event()
LOCK=threading.Lock()

class Power(ctypes.Structure):
    _fields_=[('ac',ctypes.c_byte),('flags',ctypes.c_byte),('pct',ctypes.c_byte),('state',ctypes.c_byte),
              ('life',ctypes.c_uint32),('full',ctypes.c_uint32)]

def win(command,timeout=30):
    return subprocess.check_output(command,stderr=subprocess.STDOUT,timeout=timeout,
                                   creationflags=subprocess.CREATE_NO_WINDOW)

def sample():
    p=Power()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
        raise RuntimeError('Windows power telemetry unavailable')
    vm=psutil.virtual_memory()
    values=win(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'],8).decode().strip().split(',')
    temp,used,total,util=map(float,values)
    process=psutil.Process()
    pids={i.pid for i in [process,*process.children(recursive=True)]}
    memory=0
    for proc in psutil.process_iter(['name','memory_info']):
        name=(proc.info['name'] or '').lower()
        if proc.pid in pids or name in ('vmmemwsl','vmmemwsl.exe','vmmem','vmmem.exe','adb.exe'):
            mem=proc.info['memory_info']
            if mem:
                memory+=mem.rss
    return dict(time=time.time(),host_memory_total_bytes=vm.total,host_memory_available_bytes=vm.available,
                project_RAM_bytes=memory,AC_connected=p.ac==1,gpu_temp_C=temp,gpu_memory_used_MiB=used,
                gpu_memory_total_MiB=total,gpu_compute_utilization_percent=util,disk_free_bytes=shutil.disk_usage(ART).free)

def telemetry():
    while not STOP.is_set():
        if (ROOT/'STOP_REQUEST').exists():
            STOP.set()
            for lane in ('gpu','cpu'):
                (ROOT/lane).mkdir(exist_ok=True)
                (ROOT/lane/'PAUSE_REQUEST').touch()
            return
        try:
            health=sample()
            save(ROOT/'HOST.json',health)
            pressure=ROOT/'cpu/YIELD_REQUEST'
            if health['project_RAM_bytes']>8_300_000_000:
                pressure.parent.mkdir(exist_ok=True)
                pressure.touch()
            elif health['project_RAM_bytes']<7_800_000_000:
                pressure.unlink(missing_ok=True)
        except Exception as exc:
            save(ROOT/'HOST_ERROR.json',dict(time=time.time(),error=str(exc)))
        STOP.wait(5)

def path_wsl(path):
    p=path.resolve()
    return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]

def worker(action,name=None,seed=None):
    env={'ECG_SESSION':'local-architecture','ECG_DATA_ROOT':path_wsl(DATA),
         'ECG_OUTPUT_ROOT':path_wsl(ART),'ECG_FROZEN_DATA':path_wsl(FROZEN),
         'ECG_DATASET_PACKAGES':path_wsl(DATASETS),
         'TF_NUM_INTRAOP_THREADS':'4' if action in ('train','smoke') else '2',
         'TF_NUM_INTEROP_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'0' if action in ('train','smoke') else '-1'}
    lease=DATA_OWNER/'gpu.lock' if action in ('train','smoke') else ROOT/'cpu.lock'
    args=['wsl.exe','-d',DISTRO,'--','env',*[f'{k}={v}' for k,v in env.items()],
          'flock','-n','-E','75',path_wsl(lease),
          path_wsl(HERE.parent/'code/.venv-training/bin/python'),'-u',path_wsl(HERE/'local_backend.py'),action]
    args += [str(i) for i in (name,seed) if i is not None]
    log=ROOT/'logs'/('_'.join([str(x) for x in (action,name,seed) if x is not None])+'.log')
    with log.open('a',encoding='utf-8') as out:
        p=subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        key='gpu' if action in ('train','smoke') else 'cpu'
        save(ROOT/f'{key}_job.json',dict(action=action,model=name,seed=seed,pid=p.pid,time=time.time(),log=str(log)))
        status=p.wait()
    return status

def host_safe(lane, resuming=False):
    h=read(ROOT/'HOST.json',{})
    if (time.time()-h.get('time',0)>25 or not h.get('AC_connected') or
        h.get('host_memory_available_bytes',0)<4*GIB or h.get('disk_free_bytes',0)<(13 if lane=='gpu' else 10)*GIB):
        return False
    if h['project_RAM_bytes']>(7_800_000_000 if lane=='cpu' else 8_500_000_000):
        return False
    return lane!='gpu' or h['gpu_temp_C']<=(78 if resuming else 79)

def wait_resources(lane):
    stable=None
    resuming=(ROOT/lane/'PAUSE_STATUS.json').exists()
    while not STOP.is_set():
        if host_safe(lane,resuming) and not (ROOT/lane/'YIELD_REQUEST').exists():
            stable=stable or time.monotonic()
            if not resuming or time.monotonic()-stable>=120:
                (ROOT/lane/'PAUSE_STATUS.json').unlink(missing_ok=True)
                return True
        else:
            stable=None
        STOP.wait(5)
    return False

def checked_worker(action,name=None,seed=None):
    lane='gpu' if action in ('smoke','train') else 'cpu'
    non_lock_pause=False
    while not STOP.is_set() and wait_resources(lane):
        rc=worker(action,name,seed)
        if rc==0: return not STOP.is_set()
        if rc!=75:
            raise RuntimeError(f'{action} {name or ""} {seed or ""} failed with exit {rc}')
        pause=read(ROOT/lane/'PAUSE_STATUS.json',{})
        if not pause and non_lock_pause:
            raise RuntimeError(f'{lane} worker lock remains occupied')
        non_lock_pause=not pause
        if pause.get('checkpoint_error') or '85C' in pause.get('reason',''):
            raise RuntimeError(str(pause))
        STOP.wait(5)
    return False

def phone_job(name,seed,dataset,fixture=False):
    failures=0
    while not STOP.is_set():
        try:
            phone.execute(name,seed,dataset,STOP,fixture)
            return True
        except (phone.DeviceWait,subprocess.TimeoutExpired) as exc:
            save(ROOT/'PHONE_WORK.json',dict(status='WAITING',reason=str(exc),time=time.time()))
            STOP.wait(15)
        except phone.AttemptError as exc:
            if any(x in str(exc) for x in ('heartbeat','thermal','temperature','not_interactive','not_foreground')):
                failures=0
            else:
                failures+=1
            save(ROOT/'PHONE_WORK.json',dict(status='RETRY',reason=str(exc),time=time.time()))
            if failures>=3 or 'package import failed' in str(exc):
                raise
            STOP.wait(15)
    return False

def gpu_lane():
    for name,seed in JOBS:
        if not verify_local_wsl(): return
        if not checked_worker('train',name,seed): return
    save(ROOT/'GPU_DONE.json',dict(status='PASS',runs=len(JOBS)))


def manager_active(root):
    with (root/'manager.lock').open('r+b') as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        return False


def wait_previous_lane(lane):
    while not STOP.is_set():
        if lane=='GPU':
            if read(PARENT/'GPU_DONE.json')==dict(status='PASS',runs=9):
                return True
        elif (lane=='CPU' and (PARENT/'CPU_DONE.json').is_file()) or not manager_active(PARENT):
            return True
        save(ROOT/f'{lane}_WORK.json',dict(status='WAITING',reason=f'64-unit campaign owns {lane}',time=time.time()))
        STOP.wait(30)
    return False


def cpu_lane():
    if not wait_previous_lane('CPU'): return
    for name in PLAN['models']:
        if not checked_worker('fixture',name): return
    # Publish newly trained packages before taking another long Keras evaluation.
    pending=list(JOBS)
    while pending and not STOP.is_set():
        ready=[(n,s) for n,s in pending if (run_dir(n,s)/'RESULT.json').exists()]
        for n,s in ready:
            if not (run_dir(n,s)/'tflite/ACCEPTED.json').exists():
                if not checked_worker('convert',n,s): return
        if not ready:
            STOP.wait(10)
            continue
        n,s=ready[0]
        if not checked_worker('evaluate',n,s): return
        pending.remove((n,s))
    if not STOP.is_set():
        if checked_worker('audit'):
            save(ROOT/'CPU_DONE.json',dict(status='PASS',evaluations=len(JOBS)*len(PLAN['coverage']),conversions=len(JOBS)))

def phone_lane():
    if not wait_previous_lane('PHONE'): return
    name,seed=JOBS[0]
    while not (ROOT/'smoke'/name/'ACCEPTED.json').is_file():
        if (ROOT/'CPU_ERROR.json').is_file(): return
        save(ROOT/'PHONE_WORK.json',dict(status='WAITING',reason='Waiting for the converted phone fixture',time=time.time()))
        if STOP.wait(10): return
    if not phone_job(name,seed,'fixture',True): return
    for name,seed in JOBS:
        ready=run_dir(name,seed)/'tflite/ACCEPTED.json'
        while not STOP.is_set() and not ready.exists():
            if (ROOT/'CPU_ERROR.json').is_file(): return
            STOP.wait(10)
        if STOP.is_set(): return
        for dataset in PLAN['coverage']:
            if not phone_job(name,seed,dataset): return
    save(ROOT/'PHONE_DONE.json',dict(status='PASS',sessions=len(JOBS)*len(PLAN['coverage'])))

def lane_target(name,f):
    try:
        f()
    except Exception as exc:
        save(ROOT/f'{name}_ERROR.json',dict(time=time.time(),error=str(exc),traceback=traceback.format_exc()))
        if name=='GPU':
            STOP.set()

def snapshot():
    trained=sum((run_dir(n,s)/'RESULT.json').exists() for n,s in JOBS)
    converted=sum((run_dir(n,s)/'tflite/ACCEPTED.json').exists() for n,s in JOBS)
    keras=sum((run_dir(n,s)/f'PRED_macro_f1_{d}_METRICS.json').exists() for n,s in JOBS for d in PLAN['coverage'])
    phone_sessions=sum((ROOT/'phone'/f'd23_local1122_{n}_s{s}_{d}'/'COMPLETE.json').exists()
                       for n,s in JOBS for d in PLAN['coverage'])
    names=['HOST','MANAGER','INPUTS','PREFLIGHT','CURRENT_WORK','CPU_WORK','PHONE_WORK','PHONE_RESOURCE','GPU_ERROR','CPU_ERROR','PHONE_ERROR']
    result=dict(time=time.time(),training=trained,converted=converted,keras=keras,phone=phone_sessions)
    result.update({name:read(ROOT/f'{name}.json') for name in names})
    return result

def monitor():
    entries=sorted((ROOT/'progress').glob('*.json'))
    last=read(entries[-1],{}).get('time',0) if entries else 0
    while not STOP.wait(max(0,min(1200,last+1200-time.time()))):
        result=snapshot()
        save(ROOT/'PROGRESS.json',result)
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
        save(ROOT/'progress'/f'{stamp}.json',result)
        last=result['time']

def verify_local_wsl():
    raw=win(['wsl.exe','-d',DISTRO,'--','sh','-c','head -n1 /proc/meminfo && nproc && cat /proc/swaps'],60).decode().splitlines()
    kb,cpus=int(raw[0].split()[1]),int(raw[1])
    if not (7*GIB<=kb*1024<=8*GIB and cpus==8 and len(raw)==3):
        raise RuntimeError('Existing WSL limits differ: '+repr(raw))
    save(ROOT/'WSL_PROFILE.json',dict(status='PASS',memory_bytes=kb*1024,cpus=cpus,swap=0))
    return True


def profile_for_pipeline(restore=False):
    before=DATA_OWNER/'wslconfig.before'
    applied=DATA_OWNER/'wslconfig.applied'
    original,temporary=before.read_bytes(),applied.read_bytes()
    profile=Path.home()/'.wslconfig'
    current=profile.read_bytes()
    if restore and (manager_active(PARENT) or current!=temporary):
        return
    if not restore and (manager_active(DATA_OWNER) or current not in (original,temporary)):
        raise RuntimeError('The existing WSL profile cannot be inherited')
    desired=original if restore else temporary
    if current!=desired:
        pending=profile.with_name('.wslconfig.ecg-width32.tmp')
        pending.write_bytes(desired)
        os.replace(pending,profile)
    save(ROOT/('WSL_RESTORED.json' if restore else 'WSL_PROFILE_OWNER.json'),dict(status='PASS',time=time.time()))


def supervise(preflight_only=False):
    if not FROZEN.exists(): raise RuntimeError('Frozen dataset directory missing')
    save(ROOT/'MANAGER.json',dict(status='PREPARING',pid=os.getpid(),time=time.time()))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    threads=[]
    audit_complete=False
    try:
        verify_local_wsl()
        profile_for_pipeline()
        threading.Thread(target=telemetry,daemon=True).start()
        if not checked_worker('prepare'): return
        if (ROOT/'STOP_REQUEST').exists(): return
        save(ROOT/'MANAGER.json',dict(status='WAITING_FOR_GPU',pid=os.getpid(),time=time.time()))
        if not wait_previous_lane('GPU'): return
        code=sha(HERE/'SOURCE_MANIFEST.json')
        receipt=read(ROOT/'PREFLIGHT.json')
        if not receipt or receipt.get('manifest')!=code:
            for name in PLAN['models']:
                d=ROOT/'smoke'/name
                if not read(d/'GPU.json'):
                    if not checked_worker('smoke',name): return
            if (ROOT/'STOP_REQUEST').exists(): return
            save(ROOT/'PREFLIGHT.json',dict(status='PASS',manifest=code,architectures=list(PLAN['models']),time=time.time()))
        if preflight_only: return
        save(ROOT/'PRELAUNCH.json',dict(status='READY',protocol='lstm-readout-validation-only',manifest=code,maximum=len(JOBS)))
        save(ROOT/'MANAGER.json',dict(status='RUNNING',pid=os.getpid(),time=time.time()))
        threads=[threading.Thread(target=lane_target,args=('GPU',gpu_lane),daemon=True)]
        for t in threads: t.start()
        while any(t.is_alive() for t in threads):
            if STOP.wait(15):
                for lane in ('gpu','cpu'):
                    (ROOT/lane).mkdir(exist_ok=True)
                    (ROOT/lane/'PAUSE_REQUEST').touch()
                break
            if (ROOT/'STOP_REQUEST').exists():
                STOP.set()
        if not STOP.is_set() and read(ROOT/'GPU_DONE.json') == dict(status='PASS', runs=len(JOBS)):
            if checked_worker('validation_audit'):
                audit_complete=True
    finally:
        STOP.set()
        for t in threads: t.join()
        for lane in ('gpu','cpu'):
            (ROOT/lane/'PAUSE_REQUEST').unlink(missing_ok=True)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if (ROOT/'WSL_PROFILE_OWNER.json').exists():
            profile_for_pipeline(restore=True)
        save(ROOT/'MANAGER.json',dict(status='COMPLETE' if audit_complete else 'STOPPED',pid=os.getpid(),time=time.time()))
        save(ROOT/'PROGRESS.json',snapshot())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['run','preflight','status','pause'])
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if a.mode=='status':
        import json
        print(json.dumps(snapshot(),ensure_ascii=False))
        return
    if a.mode=='pause':
        (ROOT/'STOP_REQUEST').touch()
        return
    with (ROOT/'manager.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        (ROOT/'STOP_REQUEST').unlink(missing_ok=True)
        for lane in ('GPU','CPU','PHONE'):
            (ROOT/f'{lane}_ERROR.json').unlink(missing_ok=True)
        (ROOT/'logs').mkdir(exist_ok=True)
        DATA.mkdir(exist_ok=True)
        threading.Thread(target=monitor,daemon=True).start()
        try:
            supervise(a.mode=='preflight')
        except Exception as exc:
            save(ROOT/'MANAGER_ERROR.json',dict(time=time.time(),error=str(exc),traceback=traceback.format_exc()))
            raise

if __name__=='__main__':
    main()
