"""Run the supplied three-fold paired comparison; preserve any partial failed output."""
import json,os,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
def main():
 subprocess.run([sys.executable,str(BASE/'preflight.py')],check=True);status=[]
 for fold in range(3):
  out=BASE/f'roi_fold{fold}'
  if (out/'paired_training_audit.json').exists():print('COMPLETE_OUTPUT_RETAINED',fold,flush=True);continue
  assert not out.exists(),'Do not overwrite partial output'
  cmd=[sys.executable,'-u',str(BASE/'compare_audited.py'),'--study-root',str(BASE.parent/'motor_unsup_20261205'),'--previous',str(BASE.parent/'localization_448_20261206'),'--fold',str(fold),'--out',str(out)];print('START_ROI_FOLD',fold,flush=True);start=time.monotonic()
  with (BASE/f'roi_fold{fold}.log').open('w',encoding='utf-8') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6'})
  status.append({'fold':fold,'exit_code':r.returncode,'seconds':time.monotonic()-start});(BASE/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');print('END_ROI_FOLD',status[-1],flush=True)
  if r.returncode:raise SystemExit(r.returncode)
 print('ALL_THREE_ROI_FOLDS_COMPLETE',flush=True)
if __name__=='__main__':main()
