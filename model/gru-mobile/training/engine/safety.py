"""Stage-aware VM guard. A pause requests a durable boundary, never changes science.

Docker enforces CPU/RAM ceilings. Host RAM, disk and whole-device GPU telemetry
are observed here. Signals only set flags; callbacks run at ordinary boundaries.
"""
from common import *
import shutil,subprocess,signal,threading
GIB=1024**3

class SafePause(RuntimeError):
 code=75

def _proc_memory():
 values={}
 for line in Path('/proc/meminfo').read_text().splitlines():
  key,value=line.split(':',1);values[key]=int(value.strip().split()[0])*1024
 if 'MemAvailable' not in values or not values.get('MemTotal'):raise RuntimeError('Host MemAvailable telemetry unavailable')
 return values['MemTotal'],values['MemAvailable']

def container_limits():
 base=Path('/sys/fs/cgroup');out={}
 for name in ('cpu.max','memory.max','memory.swap.max','memory.events'):
  p=base/name;out[name]=p.read_text().strip() if p.exists() else None
 return out

def validate_container_limits(values,profile):
 """Fail closed if cgroup-v2 hard limits are missing, unlimited, or too loose."""
 try:
  quota_text,period_text=values['cpu.max'].split()
  if quota_text=='max':raise ValueError('CPU quota is unlimited')
  quota,period=int(quota_text),int(period_text)
  memory=int(values['memory.max']);swap=int(values['memory.swap.max'])
 except (KeyError,AttributeError,TypeError,ValueError) as exc:
  raise RuntimeError('Required cgroup-v2 CPU/RAM/no-swap limits unavailable or unlimited') from exc
 if quota<=0 or period<=0 or quota>profile['cpu_threads']*period:raise RuntimeError('Container CPU hard quota exceeds 4 CPUs or is invalid')
 if memory<=0 or memory>profile['container_memory_gib']*GIB:raise RuntimeError('Container RAM hard limit exceeds 8GiB or is invalid')
 if swap!=0:raise RuntimeError('Container swap limit must be zero')
 return dict(cpu_quota=quota,cpu_period=period,cpu_limit=quota/period,memory_max_bytes=memory,swap_max_bytes=swap,cgroup_version=2)

class Guard:
 def __init__(self,stage='train',resource_profile=None,sample=None,clock=None,
              output_root=None,disk_root=None,sleeper=None):
  self.stage=stage;self.callback=None;self.last=None;self.hot_since=None
  self.clock=clock or time.monotonic;self.sleeper=sleeper or time.sleep
  profile=resource_profile or os.environ.get('ECG_RESOURCE_PROFILE') or MAIN/'configs/resource_profile.json'
  self.profile=dict(profile) if isinstance(profile,dict) else read(profile)
  if not self.profile:raise RuntimeError('Resource profile missing')
  self.output_root=Path(output_root or ROOT);self.disk_root=Path(disk_root or RUNS.parent)
  self.gpu_required=stage in self.profile['gpu_stages'];self.sample_fn=sample
  self.require_container_limits=os.environ.get('ECG_REQUIRE_CONTAINER_LIMITS')=='1';self.container_snapshot=None
  self._started=False;self._signal=None;self._old_signals={};self._in_callback=False
  if threading.current_thread() is threading.main_thread():
   for sig in (signal.SIGINT,signal.SIGTERM):
    self._old_signals[sig]=signal.getsignal(sig);signal.signal(sig,self._signal_requested)
 def _signal_requested(self,signum,frame):self._signal=signum
 def close(self):
  if threading.current_thread() is threading.main_thread():
   for sig,old in self._old_signals.items():signal.signal(sig,old)
  self._old_signals={}
 def gpu_memory_limit_mib(self):return int(self.profile['tf_gpu_memory_mib'])
 def _container_check(self):
  # Injected resource samples belong only to synthetic tests, not real admission.
  if self.require_container_limits and self.sample_fn is None:self.container_snapshot=validate_container_limits(container_limits(),self.profile)
 def _sample(self):
  if self.sample_fn is not None:return dict(self.sample_fn())
  total,available=_proc_memory();usage=shutil.disk_usage(self.disk_root)
  result=dict(host_memory_total_bytes=total,host_memory_available_bytes=available,
      disk_total_bytes=usage.total,disk_free_bytes=usage.free)
  if self.gpu_required:
   command=['nvidia-smi','--id='+os.environ.get('ECG_GPU_DEVICE','0'),
    '--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu',
    '--format=csv,noheader,nounits']
   raw=subprocess.check_output(command,text=True,timeout=self.profile['gpu_query_timeout_seconds']).strip()
   lines=raw.splitlines()
   if len(lines)!=1:raise RuntimeError('Exactly one selected GPU required')
   values=[float(x.strip()) for x in lines[0].split(',')]
   if len(values)!=4:raise RuntimeError('GPU telemetry format changed')
   result.update(gpu_temp_C=values[0],gpu_memory_used_MiB=values[1],gpu_memory_total_MiB=values[2],gpu_compute_utilization_percent=values[3])
  return result
 def _reason(self,s,preflight=False,resuming=False):
  p=self.profile
  required=['host_memory_total_bytes','host_memory_available_bytes','disk_total_bytes','disk_free_bytes']
  if self.gpu_required:required+=['gpu_temp_C','gpu_memory_used_MiB','gpu_memory_total_MiB']
  if any(k not in s or not isinstance(s[k],(int,float)) or not finite(s[k]) for k in required):return 'Telemetry incomplete or non-finite'
  if s['host_memory_total_bytes']<=0 or s['disk_total_bytes']<=0:return 'Telemetry totals invalid'
  reserve=s['host_memory_total_bytes']*p['host_available_fraction_min']
  if s['host_memory_available_bytes']<reserve:return 'Host available RAM below 20% reserve'
  if preflight and s['host_memory_available_bytes']<reserve+p['container_memory_gib']*GIB:return 'Insufficient host RAM for 8GiB stage plus host reserve'
  disk_reserve=max(p['disk_free_gib_min']*GIB,s['disk_total_bytes']*p['disk_free_fraction_min'])
  if s['disk_free_bytes']<disk_reserve:return 'Disk free space below registered reserve'
  if self.gpu_required:
   if s['gpu_temp_C']>=p['stop_temperature_c']:return 'GPU temperature >=85C: safe stop'
   if s['gpu_memory_total_MiB']<=0:return 'GPU memory total invalid'
   ceiling=s['gpu_memory_total_MiB']*p['gpu_global_used_fraction_pause']
   if s['gpu_memory_used_MiB']>=ceiling:return 'Global VRAM at or above 80%'
   if preflight and s['gpu_memory_used_MiB']+p['tf_gpu_memory_mib']+p['gpu_overhead_reserve_mib']>ceiling:return 'Insufficient GPU headroom for allocator plus overhead reserve'
   if s['gpu_temp_C']>=p['stop_temperature_c']:return 'GPU temperature >=85C: safe stop'
   if resuming and s['gpu_temp_C']>p['resume_temperature_c']:return 'GPU must cool to <=78C before manual resume'
   if s['gpu_temp_C']>=p['pause_temperature_c']:
    if self.hot_since is None:self.hot_since=self.clock()
    if self.clock()-self.hot_since>=p['pause_temperature_duration_seconds']:return 'GPU temperature >=80C for 30s'
   else:self.hot_since=None
  return None
 def _pause(self,reason,snapshot=None):
  self.output_root.mkdir(parents=True,exist_ok=True)
  record=dict(status='PAUSED',stage=self.stage,time=time.time(),reason=reason,manual_resume_required=True,
    checkpoint_policy='Last committed checkpoint remains authoritative if a new checkpoint cannot be written',resource=json_safe(snapshot))
  save(self.output_root/'PAUSE_STATUS.json',record)
  if self.callback and not self._in_callback:
   self._in_callback=True
   try:self.callback();record['boundary_checkpoint']='committed'
   except Exception as exc:record['boundary_checkpoint']='failed; retain previous committed state';record['checkpoint_error']=str(exc)
   finally:self._in_callback=False
  save(self.output_root/'PAUSE_STATUS.json',record)
  raise SafePause(reason+'; use explicit resource resume check, then rerun the same command')
 def __call__(self,force=False):
  now=self.clock()
  if self._signal is not None:self._pause('Signal requested: '+str(self._signal))
  if (self.output_root/'PAUSE_REQUEST').exists():self._pause('Manual PAUSE_REQUEST')
  previous=read(self.output_root/'PAUSE_STATUS.json',{})
  if previous.get('status')=='PAUSED':raise SafePause('Previous safe pause requires explicit resume check: '+str(previous.get('reason','unknown')))
  if not force and self.last is not None and now-self.last<self.profile['guard_seconds']:return
  self.output_root.mkdir(parents=True,exist_ok=True);self.disk_root.mkdir(parents=True,exist_ok=True)
  begin=self.clock()
  try:self._container_check();s=self._sample()
  except Exception as exc:self._pause('Telemetry unavailable: '+str(exc))
  elapsed=self.clock()-begin
  if elapsed>self.profile['telemetry_max_age_seconds']:self._pause('Telemetry stale',s)
  s.update(time=time.time(),stage=self.stage,age_seconds=elapsed)
  if self.container_snapshot is not None:s['container_limits']=self.container_snapshot
  reason=self._reason(s,preflight=not self._started)
  save(self.output_root/'RESOURCE_STATUS.json',json_safe(s))
  if reason:self._pause(reason,s)
  self.last=now;self._started=True;return s
 def preflight(self):return self(force=True)
 def resume_check(self,automatic=False):
  """Explicit action: observe 120 safe seconds, clear request, return only."""
  stable=None;self._signal=None;self.disk_root.mkdir(parents=True,exist_ok=True)
  while True:
   now=self.clock()
   if automatic and (self.output_root/'PAUSE_REQUEST').exists():raise SafePause('Operator paused queue')
   if self._signal is not None:raise SafePause('Resume check interrupted')
   try:self._container_check();s=self._sample();reason=self._reason(s,preflight=True,resuming=True)
   except Exception as exc:raise SafePause('Resume telemetry unavailable: '+str(exc)) from exc
   self.output_root.mkdir(parents=True,exist_ok=True)
   save(self.output_root/'RESOURCE_STATUS.json',json_safe(dict(s,time=time.time(),stage='resume-check')))
   if reason:raise SafePause('Resume not ready: '+reason)
   if stable is None:stable=now
   if now-stable>=self.profile['resume_stable_seconds']:break
   self.sleeper(self.profile['guard_seconds'])
  if not automatic:(self.output_root/'PAUSE_REQUEST').unlink(missing_ok=True)
  save(self.output_root/'PAUSE_STATUS.json',dict(status='RESUME_READY',stage=self.stage,time=time.time(),safe_seconds=now-stable,automatic_restart=False))
  self.hot_since=None;self.last=None;self._started=False
  return s

def finite(value):
 import math
 return math.isfinite(value)

def json_safe(value):
 if isinstance(value,float) and not finite(value):return None
 if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
 return value
