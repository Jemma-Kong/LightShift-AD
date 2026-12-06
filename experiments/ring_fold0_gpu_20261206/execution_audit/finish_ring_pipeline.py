"""Continue authorized serial evaluation after this specific trainer exits."""
from pathlib import Path
import json,os,subprocess,sys,time
import psutil

BASE=Path(__file__).resolve().parent;S=BASE/'ring_fold0_20261206'
deadline=time.monotonic()+2400
while True:
    trainers=[]
    for proc in psutil.process_iter(['pid','name','cmdline']):
        try:
            args=proc.info['cmdline'] or []
            if proc.info['name']=='python.exe' and any(Path(a).name=='run_ring_audited.py' for a in args):trainers.append(proc.info['pid'])
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if not trainers:break
    assert time.monotonic()<deadline,'Trainer timeout; inspect original run, never silently restart'
    time.sleep(5)
audit=json.loads((S/'audit/training_audit.json').read_text(encoding='utf-8'))
assert audit['status']=='complete',audit['status']
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6')
for script,logname in [('run_ring_timing_guarded.py','ring_timing.log'),('analyze_ring_results.py','ring_analysis.log'),('verify_ring_models.py','ring_model_verification.log'),('package_ring_results.py','ring_package.log')]:
    print('START',script,flush=True)
    path=BASE/logname;assert not path.exists(),path
    with path.open('x',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u',str(BASE/script)],cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('DONE',script,flush=True)
print('RING_ALL_COMPLETE',flush=True)
