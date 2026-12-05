"""Execute the six authorized GPU jobs sequentially with unbuffered per-run logs."""
from pathlib import Path
import json,subprocess,sys,time
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205'
def main():
 subprocess.run([sys.executable,str(BASE/'preflight.py')],check=True);status=[]
 for size in [224,448]:
  for fold in [0,1,2]:
   out=BASE/f'dev_{size}_fold{fold}'
   if (out/'access_audit.json').exists():print('COMPLETED_RUN_RETAINED',size,fold,flush=True);continue
   assert not out.exists(),'Existing partial output must be retained, not overwritten'
   cmd=[sys.executable,'-u',str(BASE/'run_resolution_audited.py'),'--study-root',str(STUDY),'--size',str(size),'--fold',str(fold),'--out',str(out)];start=time.monotonic();print('START_RUN',size,fold,flush=True)
   with (BASE/f'dev_{size}_fold{fold}.log').open('w',encoding='utf-8') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**__import__('os').environ,'PYTHONIOENCODING':'utf-8'})
   status.append({'size':size,'fold':fold,'exit_code':r.returncode,'seconds':time.monotonic()-start});(BASE/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
   print('END_RUN',status[-1],flush=True)
   if r.returncode:raise SystemExit(r.returncode)
 print('ALL_SIX_RUNS_COMPLETE',flush=True)
if __name__=='__main__':main()
