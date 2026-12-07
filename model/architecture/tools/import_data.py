"""Resumable standard-library data import. Never overwrite a mismatching file."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,tarfile,os,shutil,time,sys
sys.dont_write_bytecode=True

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def safe_path(root,name):
 part=PurePosixPath(name)
 if part.is_absolute() or not part.parts or '..' in part.parts or '\\' in name or ':' in name:raise ValueError('Unsafe archive path '+name)
 p=(root/Path(*part.parts)).resolve()
 if not p.is_relative_to(root.resolve()):raise ValueError('Archive path escapes destination')
 return p
def write_json(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.writing');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8');os.replace(tmp,path)

def extract(archive,destination,verify_only=False,enforce_reserve=True):
 archive=Path(archive).resolve();destination=Path(destination).resolve();side=archive.with_suffix(archive.suffix+'.sha256')
 if not side.exists():raise FileNotFoundError('Transfer the archive .sha256 sidecar too')
 expected=side.read_text(encoding='utf-8-sig').split()[0]
 if len(expected)!=64 or sha(archive)!=expected:raise RuntimeError('Archive SHA256 mismatch')
 destination.mkdir(parents=True,exist_ok=True)
 old=destination/'DATA_PACKAGE_MANIFEST.json';seen=set();completed=0
 with tarfile.open(archive,'r|gz') as tar:
  first=tar.next()
  if first is None or first.name!='DATA_PACKAGE_MANIFEST.json' or not first.isfile() or first.size>32*1024**2:raise RuntimeError('Missing/oversized first manifest')
  manifest=json.load(tar.extractfile(first))
  if manifest.get('format')!='ECG_VM_DATA_v1' or manifest.get('trained_weights_included') is not False:raise RuntimeError('Wrong data package format')
  if old.exists() and json.loads(old.read_text())!=manifest:raise RuntimeError('Existing data root belongs to another package')
  targets={name:safe_path(destination,name) for name in manifest['files']}
  needed=sum(entry['bytes'] for name,entry in manifest['files'].items() if not targets[name].exists())
  usage=shutil.disk_usage(destination);reserve=max(20*1024**3,int(.2*usage.total)) if enforce_reserve else 0
  if not verify_only and usage.free<needed+reserve:raise RuntimeError('Insufficient disk for data plus20%/20GiB reserve')
  if not verify_only:write_json(old,manifest)
  for member in tar:
   if member.offset==first.offset:continue
   name=member.name
   if name not in manifest['files'] or name in seen or not member.isfile() or member.issym() or member.islnk():raise RuntimeError('Unexpected/duplicate/nonregular archive member '+name)
   entry=manifest['files'][name];target=targets[name];seen.add(name)
   if member.size!=entry['bytes']:raise RuntimeError('Archive member size differs '+name)
   if target.exists():
    if not target.is_file() or target.stat().st_size!=entry['bytes'] or sha(target)!=entry['sha256']:raise RuntimeError('Existing file differs; preserved for inspection '+name)
   elif verify_only:
    # Verify archive member bytes even before extracting any files.
    h=hashlib.sha256()
    with tar.extractfile(member) as source:
     for block in iter(lambda:source.read(8388608),b''):h.update(block)
    if h.hexdigest()!=entry['sha256']:raise RuntimeError('Archive content mismatch '+name)
   else:
    target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix(target.suffix+'.importing');h=hashlib.sha256()
    with tar.extractfile(member) as source,tmp.open('wb') as sink:
     for block in iter(lambda:source.read(8388608),b''):sink.write(block);h.update(block)
     sink.flush();os.fsync(sink.fileno())
    if h.hexdigest()!=entry['sha256']:raise RuntimeError('Imported content mismatch '+name)
    os.replace(tmp,target)
   completed+=1
   if completed%1000==0:print(json.dumps(dict(phase='DATA_IMPORT',completed=completed,total=len(targets))),flush=True)
 if seen!=set(manifest['files']):raise RuntimeError('Archive member coverage incomplete')
 result=dict(status='PASS',format=manifest['format'],archive_sha256=expected,files=completed,verify_only=verify_only,trained_weights_included=False,time=time.time())
 if not verify_only:
  # Create this as the importing host user before Docker bind-mounts it. A
  # Docker-created missing source directory would otherwise be root-owned.
  (destination/'processed').mkdir(exist_ok=True)
  write_json(destination/'IMPORT_VERIFIED.json',result)
 print(json.dumps(result,indent=2));return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--verify-only',action='store_true');a=p.parse_args();extract(a.archive,a.destination,a.verify_only)
if __name__=='__main__':main()
