"""Run the unchanged timing driver with GT-read guards in its fresh workers."""
from pathlib import Path
import json, os, runpy, subprocess, sys

BASE=Path(__file__).resolve().parent;study=BASE/'ring_fold0_20261206'
root=Path(json.loads((study/'audit/preflight.json').read_text(encoding='utf-8'))['root'])
assert not (root/'fold0_timing').exists(), 'New timing output required'
real_run=subprocess.run
commands=[]
def launch(args,*a,**kw):
    assert args[0]==sys.executable and Path(args[1])==root/'benchmark_worker.py'
    actual=[args[0],str(BASE/'guarded_ring_worker.py'),'--worker',args[1],*args[2:]]
    commands.append(actual)
    return real_run(actual,*a,**kw)
subprocess.run=launch
os.environ['OMP_NUM_THREADS']='6';os.environ['MKL_NUM_THREADS']='6'
sys.path.insert(0,str(root))
try:runpy.run_path(str(root/'time_ring.py'),run_name='__main__')
finally:(study/'audit/timing_commands.json').write_text(json.dumps(commands,ensure_ascii=False,indent=2),encoding='utf-8')
