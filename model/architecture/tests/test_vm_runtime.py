"""VM-only orchestration regressions: no TensorFlow, real data, or training.

Temporary fixtures exercise admission crash recovery and process locking.
Safety samples are injected; Docker/GPU hard-limit acceptance remains a VM task.
"""
import contextlib,importlib.util,io,json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch

MAIN=Path(__file__).resolve().parents[1]

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class AdmissionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name)
  with patch.dict(os.environ,dict(ECG_DATA_ROOT=str(self.base/'data'),ECG_OUTPUT_ROOT=str(self.base/'outputs'),ECG_SESSION='unit_campaign')):
   self.c=load('vm_common_fixture',MAIN/'training/engine/common.py')
  self.c.MAIN=self.base/'code';self.c.MAIN.mkdir()
  self.c.save(self.c.MAIN/'SOURCE_MANIFEST.json',{})
  self.c.save(self.c.CACHE/'COHORT.json',[dict(record_id='fixture')])
  self.c.save(self.c.CACHE/'TRAINING_RECIPE.json',dict(fixture=True))
  (self.c.CACHE/'physical.npy').write_bytes(b'synthetic checkpoint-free cache fixture')
  self.c.save(self.c.CACHE/'READY.json',dict(status='PASS',rebuilt_from_raw_on_this_workspace=True,physical_sha256=self.c.sha(self.c.CACHE/'physical.npy')))
  self.config=self.c.configs()[0];self.seed=20261211
 def tearDown(self):self.tmp.cleanup()
 def entries(self):
  p=self.c.ROOT/'ADMISSION_LEDGER.jsonl';return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
 def test_repeat_admission_uses_one_entry(self):
  d,a=self.c.admit_training(self.config,self.seed);other,b=self.c.admit_training(self.config,self.seed)
  self.assertEqual((d,a),(other,b));self.assertEqual(1,len(self.entries()))
 def test_append_then_started_crash_recovers_without_new_admission(self):
  actual=self.c.save
  def broken(p,v):
   if Path(p).name=='STARTED.json':raise RuntimeError('injected interrupted STARTED commit')
   actual(p,v)
  with patch.object(self.c,'save',broken):
   with self.assertRaisesRegex(RuntimeError,'injected'):self.c.admit_training(self.config,self.seed)
  self.assertEqual(1,len(self.entries()));prior=self.entries()[0]
  d,_=self.c.admit_training(self.config,self.seed)
  self.assertEqual(prior,self.c.read(d/'STARTED.json'));self.assertEqual(1,len(self.entries()))
 def test_started_without_ledger_is_rejected(self):
  d,_=self.c.admit_training(self.config,self.seed)
  (self.c.ROOT/'ADMISSION_LEDGER.jsonl').unlink()
  with self.assertRaises(RuntimeError):self.c.admit_training(self.config,self.seed)
 def test_started_cannot_hide_tampered_ledger_identity(self):
  self.c.admit_training(self.config,self.seed);v=self.entries()[0];v['configuration_hash']='0'*64
  (self.c.ROOT/'ADMISSION_LEDGER.jsonl').write_text(json.dumps(v)+'\n')
  with self.assertRaises(RuntimeError):self.c.admit_training(self.config,self.seed)
 def test_prior_identity_mismatch_does_not_create_started(self):
  v=dict(config=self.config,seed=self.seed,configuration_hash='bad',time=0)
  self.c.append(self.c.ROOT/'ADMISSION_LEDGER.jsonl',v)
  with self.assertRaises(RuntimeError):self.c.admit_training(self.config,self.seed)
  self.assertFalse((self.c.directory(self.config,self.seed)/'STARTED.json').exists())
 def test_invalid_seed_and_noninteger_seed_never_admitted(self):
  for seed in [20261210,20261216,20261211.5]:
   with self.assertRaises((ValueError,RuntimeError)):self.c.admit_training(self.config,seed)
  self.assertFalse(self.entries())
 def test_changed_configuration_not_hidden_by_canonical_id(self):
  changed=dict(self.config,lr=.001)
  with self.assertRaises((ValueError,RuntimeError)):self.c.admit_training(changed,self.seed)
  self.assertFalse(self.entries())
 def test_orphan_checkpoint_rejected(self):
  d=self.c.directory(self.config,self.seed);self.c.save(d/'last.pointer.json',dict(fixture=True))
  with self.assertRaisesRegex(RuntimeError,'Orphan'):self.c.admit_training(self.config,self.seed)
  self.assertFalse(self.entries())
 def test_all_15_registered_admissions_are_unique(self):
  for c in self.c.configs():
   for seed in self.c.SEEDS:self.c.admit_training(c,seed)
  entries=self.entries();self.assertEqual(15,len(entries));self.assertEqual(15,len({(x['config']['id'],x['seed']) for x in entries}))
  self.c.admit_training(self.config,self.seed);self.assertEqual(15,len(self.entries()))
 def test_unverified_preprocessing_rejected(self):
  self.c.save(self.c.CACHE/'READY.json',dict(status='PENDING'))
  with self.assertRaisesRegex(RuntimeError,'preprocessing'):self.c.admit_training(self.config,self.seed)
  self.assertFalse(self.entries())
 def test_source_manifest_blocks_changed_code(self):
  p=self.c.MAIN/'fixture.py';p.write_text('initial\n')
  self.c.save(self.c.MAIN/'SOURCE_MANIFEST.json',{'fixture.py':self.c.sha(p)})
  self.c.verify(require_data=False);p.write_text('changed\n')
  with self.assertRaisesRegex(RuntimeError,'Code/dependency'):self.c.verify(require_data=False)
 def test_processed_manifest_blocks_changed_input(self):
  p=self.c.CACHE/'fixture.dat';p.write_bytes(b'first')
  self.c.save(self.c.CACHE/'MANIFEST.json',{'fixture.dat':self.c.sha(p)})
  self.c.verify();p.write_bytes(b'changed')
  with self.assertRaisesRegex(RuntimeError,'Dataset/config'):self.c.verify()

class ManualInterfaceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.cli=load('vm_manual_cli_fixture',MAIN/'main.py')
 def test_manual_roster_and_each_endpoint_parse(self):
  parser=self.cli.parser()
  for model in self.cli.MODELS:
   for seed in range(20261211,20261216):
    args=['--model',model,'--seed',str(seed),'--session','vm_unit']
    self.assertEqual('train',parser.parse_args(['train']+args).command)
    self.assertEqual('validation',parser.parse_args(['validation']+args).command)
    self.assertEqual('convert',parser.parse_args(['convert']+args).command)
    for dataset in self.cli.DATASETS:
     for action in ['evaluate','evaluate-tflite']:
      self.assertEqual(dataset,parser.parse_args([action]+args+['--dataset',dataset]).dataset)
 def test_setup_and_maintenance_interfaces_parse(self):
  for command in [['doctor'],['doctor','--gpu'],['cohort'],['preprocess','--rebuild'],['smoke-gpu'],['inspect-model','--model','lstm'],['status'],['verify','--inputs-only'],['resume-ready'],['results'],['bootstrap','--dataset','sph','--session','vm_unit']]:self.cli.parser().parse_args(command)
 def test_no_run_all_or_extra_model(self):
  for command in [['run-all'],['train','--model','transformer','--seed','20261211','--session','vm_unit']]:
   with contextlib.redirect_stderr(io.StringIO()):
    with self.assertRaises(SystemExit):self.cli.parser().parse_args(command)
 @unittest.skipUnless(os.name=='posix','Target VM uses POSIX flock')
 def test_two_processes_cannot_hold_same_project_lock(self):
  code="import importlib.util,sys;from pathlib import Path;s=importlib.util.spec_from_file_location('cli',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);\ntry:\n with m.project_lock(Path(sys.argv[2])):\n  print('LOCKED',flush=True);sys.stdin.readline()\nexcept RuntimeError as e:\n print(str(e),flush=True);sys.exit(75)"
  with tempfile.TemporaryDirectory() as td:
   argv=[sys.executable,'-B','-c',code,str(MAIN/'main.py'),str(Path(td)/'.heavy-stage.lock')]
   first=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   try:
    self.assertEqual('LOCKED',first.stdout.readline().strip())
    blocked=subprocess.run(argv,input='\n',capture_output=True,text=True,timeout=15)
    self.assertEqual(75,blocked.returncode);self.assertIn('Another heavy project stage',blocked.stdout)
    first.communicate('\n',timeout=15)
    free=subprocess.run(argv,input='\n',capture_output=True,text=True,timeout=15)
    self.assertEqual(0,free.returncode);self.assertIn('LOCKED',free.stdout)
   finally:
    if first.poll() is None:first.kill();first.communicate()
 def test_status_import_does_not_load_tensorflow_or_admit(self):
  with tempfile.TemporaryDirectory() as td:
   env=dict(os.environ,ECG_DATA_ROOT=str(Path(td)/'data'),ECG_OUTPUT_ROOT=str(Path(td)/'out'))
   code="import importlib.util,sys;s=importlib.util.spec_from_file_location('cli',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.main(['status','--session','vm_unit']);print('TF_IMPORTED='+str('tensorflow' in sys.modules))"
   proc=subprocess.run([sys.executable,'-B','-c',code,str(MAIN/'main.py')],env=env,capture_output=True,text=True,timeout=20)
   self.assertEqual(0,proc.returncode,proc.stderr);self.assertIn('TF_IMPORTED=False',proc.stdout)
   self.assertFalse(list(Path(td).rglob('ADMISSION_LEDGER.jsonl')))

class SafetyTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);self.now=0.;self.guards=[]
  with patch.dict(os.environ,dict(ECG_DATA_ROOT=str(self.base/'data'),ECG_OUTPUT_ROOT=str(self.base/'outputs'),ECG_SESSION='unit_safety')):
   self.common=load('vm_safety_common_fixture',MAIN/'training/engine/common.py')
  with patch.dict(sys.modules,{'common':self.common}):self.s=load('vm_safety_fixture',MAIN/'training/engine/safety.py')
  self.profile=json.loads((MAIN/'configs/resource_profile.json').read_text());G=1024**3
  self.values=dict(host_memory_total_bytes=31*G,host_memory_available_bytes=28*G,disk_total_bytes=521*G,disk_free_bytes=233*G,gpu_temp_C=54,gpu_memory_used_MiB=119,gpu_memory_total_MiB=12282,gpu_compute_utilization_percent=100)
 def tearDown(self):
  for g in reversed(self.guards):g.close()
  self.tmp.cleanup()
 def guard(self,stage='train',sample=None):
  g=self.s.Guard(stage,self.profile,sample or (lambda:dict(self.values)),clock=lambda:self.now,output_root=self.base,disk_root=self.base,sleeper=lambda seconds:setattr(self,'now',self.now+seconds));self.guards.append(g);return g
 def test_gpu_compute_100_is_not_memory_failure(self):self.assertEqual(6144,self.guard().gpu_memory_limit_mib());self.guard()()
 def test_cpu_stage_has_no_gpu_dependency(self):
  self.values={k:v for k,v in self.values.items() if not k.startswith('gpu')};self.guard('preprocess')()
 def test_gpu_admission_headroom(self):
  self.values['gpu_memory_used_MiB']=3000
  with self.assertRaisesRegex(self.s.SafePause,'headroom'):self.guard()()
 def test_gpu_active_80pct_pause_commits_callback(self):
  g=self.guard();g();calls=[];g.callback=lambda:calls.append(1);self.now=5;self.values['gpu_memory_used_MiB']=10000
  with self.assertRaisesRegex(self.s.SafePause,'80%'):g()
  self.assertEqual([1],calls)
 def test_ram_and_disk_reserves(self):
  for key,value in [('host_memory_available_bytes',5*1024**3),('disk_free_bytes',100*1024**3)]:
   with self.subTest(key=key):
    self.values[key]=value
    with self.assertRaises(self.s.SafePause):self.guard()()
    (self.base/'PAUSE_STATUS.json').unlink(missing_ok=True)
    self.values.update(host_memory_available_bytes=28*1024**3,disk_free_bytes=233*1024**3)
 def test_thermal_duration_and_critical_stop(self):
  self.values['gpu_temp_C']=80;g=self.guard();g()
  self.now=25;g();self.now=30
  with self.assertRaisesRegex(self.s.SafePause,'30s'):g()
  (self.base/'PAUSE_STATUS.json').unlink();self.values['gpu_temp_C']=85
  with self.assertRaisesRegex(self.s.SafePause,'85C'):self.guard()()
 def test_unavailable_nonfinite_and_stale_telemetry(self):
  def lost():raise RuntimeError('lost')
  def stale():self.now+=11;return self.values
  for sampler in [lost,lambda:dict(self.values,gpu_temp_C=float('nan')),stale]:
   with self.assertRaises(self.s.SafePause):self.guard(sample=sampler)()
   (self.base/'PAUSE_STATUS.json').unlink(missing_ok=True)
 def test_signals_only_set_flag_before_boundary(self):
  g=self.guard();calls=[];g.callback=lambda:calls.append(1);g._signal_requested(signal.SIGTERM,None)
  self.assertEqual([],calls)
  with self.assertRaisesRegex(self.s.SafePause,'Signal'):g()
  self.assertEqual([1],calls)
 def test_resume_checks_120_safe_seconds_and_starts_nothing(self):
  g=self.guard();(self.base/'PAUSE_REQUEST').write_text('pause')
  with self.assertRaises(self.s.SafePause):g()
  g.resume_check();self.assertEqual(120,self.now);self.assertFalse((self.base/'PAUSE_REQUEST').exists())
  status=self.common.read(self.base/'PAUSE_STATUS.json');self.assertEqual('RESUME_READY',status['status']);self.assertFalse(status['automatic_restart'])
 def test_resume_above78_rejected(self):
  self.values['gpu_temp_C']=79
  with self.assertRaisesRegex(self.s.SafePause,'78C'):self.guard().resume_check()
 def test_existing_pause_not_automatically_overwritten(self):
  self.common.save(self.base/'PAUSE_STATUS.json',dict(status='PAUSED',reason='original cause'))
  with self.assertRaisesRegex(self.s.SafePause,'Previous safe pause'):self.guard()()
  self.assertEqual('original cause',self.common.read(self.base/'PAUSE_STATUS.json')['reason'])
 def test_cgroup_limits_accept_registered_or_stricter_caps(self):
  actual={'cpu.max':'400000 100000','memory.max':str(8*1024**3),'memory.swap.max':'0'}
  result=self.s.validate_container_limits(actual,self.profile)
  self.assertEqual(4.,result['cpu_limit']);self.assertEqual(8*1024**3,result['memory_max_bytes'])
  stricter=dict(actual,**{'cpu.max':'200000 100000','memory.max':str(4*1024**3)})
  self.assertEqual(2.,self.s.validate_container_limits(stricter,self.profile)['cpu_limit'])
 def test_cgroup_missing_unlimited_excess_and_swap_are_rejected(self):
  valid={'cpu.max':'400000 100000','memory.max':str(8*1024**3),'memory.swap.max':'0'}
  cases=[{},dict(valid,**{'cpu.max':None}),dict(valid,**{'cpu.max':'max 100000'}),dict(valid,**{'cpu.max':'500000 100000'}),dict(valid,**{'memory.max':'max'}),dict(valid,**{'memory.max':str(9*1024**3)}),dict(valid,**{'memory.swap.max':'max'}),dict(valid,**{'memory.swap.max':'1'})]
  for value in cases:
   with self.subTest(value=value):
    with self.assertRaises(RuntimeError):self.s.validate_container_limits(value,self.profile)
 def test_official_environment_enforces_actual_cgroup_before_sampling(self):
  with patch.dict(os.environ,{'ECG_REQUIRE_CONTAINER_LIMITS':'1'}):
   g=self.s.Guard('preprocess',self.profile,clock=lambda:self.now,output_root=self.base,disk_root=self.base);self.guards.append(g)
  with patch.object(self.s,'container_limits',return_value={}),patch.object(g,'_sample',return_value=self.values) as sampled:
   with self.assertRaisesRegex(self.s.SafePause,'cgroup-v2'):g.preflight()
   sampled.assert_not_called()
  (self.base/'PAUSE_STATUS.json').unlink()
  actual={'cpu.max':'400000 100000','memory.max':str(8*1024**3),'memory.swap.max':'0'}
  with patch.object(self.s,'container_limits',return_value=actual),patch.object(g,'_sample',return_value=self.values):
   result=g.preflight();self.assertEqual(4,result['container_limits']['cpu_limit'])
 def test_single_level_image_root_common_import(self):
  code=(MAIN/'training/engine/common.py').read_text().replace('MAIN=CODE.parents[1]',"MAIN=Path('/app')")
  with patch.dict(os.environ,dict(ECG_DATA_ROOT=str(self.base/'data'),ECG_OUTPUT_ROOT=str(self.base/'outputs'))):
   namespace={'__file__':str(MAIN/'training/engine/common.py')};exec(compile(code,'single-level-common','exec'),namespace)
  self.assertEqual(Path('/'),namespace['WORK'])

if __name__=='__main__':unittest.main()
