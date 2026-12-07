"""Freeze only release code/config/docs, never research inputs or trained weights."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def inventory():
 paths=[]
 for p in ROOT.rglob('*'):
  if not p.is_file():continue
  rel=p.relative_to(ROOT)
  if rel.parts[0] in ('datasets','results','.git','__pycache__','.pytest_cache') or '__pycache__' in rel.parts:continue
  if p.name=='SOURCE_MANIFEST.json' or p.name=='.env' or (p.name.startswith('.env') and p.name.endswith('.lock')) or p.name.startswith('.docker-'):continue
  if p.suffix.lower() not in ('.py','.json','.txt','.md','.sh','.yaml','.yml','.png','.csv','.pdf') and p.name not in ('Dockerfile','.dockerignore','.gitignore','.gitattributes','.env.example'):continue
  paths.append(p)
 return {str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();v=inventory();dest=ROOT/'SOURCE_MANIFEST.json'
 if a.check:
  if json.loads(dest.read_text())!=v:raise SystemExit('Source changed; create a versioned release before a new campaign')
  print('PASS release source manifest',len(v));return
 dest.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');print('Frozen',len(v),'release files')
if __name__=='__main__':main()
