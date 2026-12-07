from pathlib import Path
import sys,runpy
sys.argv[1:1]=['train','--model','mobilenet']
runpy.run_path(str(Path(__file__).resolve().parents[1]/'main.py'),run_name='__main__')
