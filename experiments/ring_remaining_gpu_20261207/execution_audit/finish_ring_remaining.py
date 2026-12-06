"""Continue serial verification/analysis/packaging after the original runner exits."""
from pathlib import Path
import json,os,subprocess,sys,time
import psutil

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
deadline=time.monotonic()+7200
while True:
    running=[]
    for proc in psutil.process_iter(['pid','name','cmdline']):
        try:
            if proc.info['name']=='python.exe' and any(Path(v).name=='run_ring_remaining_observed.py' for v in proc.info['cmdline'] or []):running.append(proc.info['pid'])
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if not running:break
    assert time.monotonic()<deadline,'Runner timeout; inspect outputs, do not overwrite/retry silently'
    time.sleep(5)
commands=json.loads((S/'audit/commands.json').read_text(encoding='utf-8'))
assert len(commands)==6 and all(c['returncode']==0 for c in commands),commands
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUTF8='1')
for name in ['verify_ring_remaining.py','retime_frozen_ring_fold0.py','analyze_ring_threefold.py','report_ring_threefold.py','package_ring_threefold.py']:
    print('START',name,flush=True)
    path=S/'logs'/(Path(name).stem+'.log');assert not path.exists()
    with path.open('x',encoding='utf-8') as log:subprocess.run([sys.executable,'-u',str(BASE/name)],cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('DONE',name,flush=True)
print('REMAINING_EXPERIMENTS_AND_LOCAL_HANDOFF_COMPLETE',flush=True)
