"""Data regressions: safe rational resampling, identity gates, and safe imports."""
from pathlib import Path
import unittest,sys,importlib.util,tempfile,json,hashlib,tarfile,io
import numpy as np
from unittest.mock import patch
MAIN=Path(__file__).resolve().parents[1]
for name in ('training/engine','cohort','preprocessing','tools'):sys.path.insert(0,str(MAIN/name))
import preprocess,build_cohort
import import_data
class DataPipelineTests(unittest.TestCase):
 def test_native_duration_and_exact_ratio(self):
  self.assertEqual((preprocess.ratio_100(500).numerator,preprocess.ratio_100(500).denominator),(1,5))
  self.assertEqual(preprocess.ratio_100(100),1)
  self.assertFalse(preprocess.eligible(4999,500));self.assertTrue(preprocess.eligible(5000,500))
  with self.assertRaises(ValueError):preprocess.ratio_100(499.9)
 def test_resampling_output_matches_existing_fixed_ratio(self):
  from scipy.signal import resample_poly
  x=np.sin(np.arange(5000)*.04)
  q=preprocess.ratio_100(500)
  self.assertTrue(np.array_equal(resample_poly(x,q.numerator,q.denominator),resample_poly(x,1,5)))
 def test_chunk_parity_accepts_and_rejects(self):
  with tempfile.TemporaryDirectory() as td:
   a=Path(td)/'a.npy';b=Path(td)/'b.npy';np.save(a,np.arange(42,dtype='float64')[:,None]);np.save(b,np.arange(42,dtype='float64')[:,None])
   self.assertEqual(preprocess.compare_cache(a,b,7)['max_abs'],0)
   z=np.load(b);z[23]=100;np.save(b,z)
   with self.assertRaises(RuntimeError):preprocess.compare_cache(a,b,7)
 def test_unsafe_import_paths(self):
  with tempfile.TemporaryDirectory() as td:
   for name in ('../outside','/absolute','raw/../../oops','C:/drive','raw\\oops'):
    with self.assertRaises(ValueError):import_data.safe_path(Path(td),name)
 def test_archive_import_resumes_without_overwriting(self):
  with tempfile.TemporaryDirectory() as td:
   base=Path(td);archive=base/'tiny.tar.gz';dest=base/'data';blob=b'raw content'
   entry=dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest());manifest=dict(format='ECG_VM_DATA_v1',trained_weights_included=False,files={'raw/fixture.dat':entry})
   with tarfile.open(archive,'w:gz') as tar:
    for name,data in [('DATA_PACKAGE_MANIFEST.json',json.dumps(manifest).encode()),('raw/fixture.dat',blob)]:
     info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
   archive.with_suffix('.gz.sha256').write_text(import_data.sha(archive)+'  tiny.tar.gz\n')
   result=import_data.extract(archive,dest,enforce_reserve=False);self.assertEqual(result['files'],1);self.assertTrue((dest/'processed').is_dir())
   import_data.extract(archive,dest,enforce_reserve=False)
   (dest/'raw/fixture.dat').write_bytes(b'different')
   with self.assertRaises(RuntimeError):import_data.extract(archive,dest,enforce_reserve=False)
 def test_frozen_membership_and_statistics(self):
  from common import REFERENCE
  reference=REFERENCE
  if not (reference/'COHORT.json').exists():self.skipTest('Import reference data first; explicit cohort stage checks imported inputs')
  rr=json.loads((reference/'COHORT.json').read_text(encoding='utf-8-sig'));recipe=json.loads((reference/'TRAINING_RECIPE.json').read_text(encoding='utf-8-sig'))
  qa=build_cohort.validate_membership(rr,recipe);self.assertEqual(qa['source_records'],7459)
  result=preprocess.source_statistics(reference/'physical.npy',recipe);self.assertEqual(result['status'],'PASS')
 def test_preprocessing_pause_resume_and_promotion_recovery(self):
  import wfdb,os
  from scipy.signal import resample_poly
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);raw=root/'raw';raw.mkdir();ref=root/'reference';ref.mkdir();cache=root/'processed';cache.mkdir();rr=[];expected=[]
   for i in range(2):
    name='test'+str(i);digital=np.round(1000*np.sin(np.arange(5000)*.04+i)).astype('int16')[:,None]
    wfdb.wrsamp(name,fs=500,units=['mV'],sig_name=['I'],d_signal=digital,fmt=['16'],adc_gain=[1000],baseline=[0],write_dir=str(raw))
    header=raw/(name+'.hea');wave=raw/(name+'.dat')
    rr.append(dict(record_id=name,dataset='ptbxl',header_path='@RAW/'+name+'.hea',waveform_path='@RAW/'+name+'.dat',header_sha256=preprocess.sha(header),waveform_sha256=preprocess.sha(wave),native_samples=5000,native_fs=500,offset=i*1000,length=1000))
    expected.append(resample_poly(digital[:,0].astype('float64')/1000,1,5,window=('kaiser',5.),padtype='constant',cval=0.))
   np.save(ref/'physical.npy',np.concatenate(expected)[:,None])
   for file,value in [('COHORT.json',rr),('TRAINING_RECIPE.json',{}),('INDEX.json',[]),('COHORT_QA.json',{'status':'PASS'})]:(cache/file).write_text(json.dumps(value))
   (ref/'REFERENCE_MANIFEST.json').write_text(json.dumps({'physical.npy':preprocess.sha(ref/'physical.npy')}))
   class Pause:
    callback=None
    count=0
    def __call__(self):
     self.count+=1
     if self.count==2:
      self.callback();raise RuntimeError('fixture pause')
   values={'CACHE':cache,'REFERENCE':ref,'COHORT':cache/'COHORT.json','ROOT':root/'output'}
   with patch.dict(os.environ,{'ECG_DATA_ROOT':str(root)}),patch.multiple(preprocess,**values),patch.object(build_cohort,'RAW',raw),patch.object(build_cohort,'CACHE',cache),patch.object(build_cohort,'REFERENCE',ref),patch.object(build_cohort,'validate_membership',return_value={}),patch.object(preprocess,'source_statistics',return_value={'status':'PASS'}):
    with self.assertRaisesRegex(RuntimeError,'fixture pause'):preprocess.run(True,Pause())
    self.assertEqual(json.loads((cache/'PREPROCESS_STATE.json').read_text())['completed'],[0])
    result=preprocess.run(True);self.assertEqual(result['status'],'PASS');self.assertEqual(result['comparison']['max_abs'],0)
    (cache/'READY.json').unlink();recovered=preprocess.run(True);self.assertEqual(recovered['physical_sha256'],result['physical_sha256'])
if __name__=='__main__':unittest.main()
