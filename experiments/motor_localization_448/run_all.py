"""Sequential execution of the three authorized original detector runs."""
from pathlib import Path
import json,os,subprocess,sys,time
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205'
def main():
 subprocess.run([sys.executable,str(BASE/'preflight.py')],check=True);assert json.loads((BASE/'gpu_ops_smoke.json').read_text())['cuda_forward_backward_roi_align_nms']=='passed';status=[]
 for fold in range(3):
  out=BASE/f'det_fold{fold}'
  if (out/'access_and_parameter_audit.json').exists():print('COMPLETED_OUTPUT_RETAINED',fold,flush=True);continue
  assert not out.exists(),'Never overwrite partial training evidence'
  cmd=[sys.executable,'-u',str(BASE/'detector_audited.py'),'--study-root',str(STUDY),'--fold',str(fold),'--out',str(out)];print('START_DETECTOR_FOLD',fold,flush=True);start=time.monotonic()
  with (BASE/f'det_fold{fold}.log').open('w',encoding='utf-8') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6'})
  status.append({'fold':fold,'exit_code':result.returncode,'seconds':time.monotonic()-start});(BASE/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8');print('END_DETECTOR_FOLD',status[-1],flush=True)
  if result.returncode:raise SystemExit(result.returncode)
 print('ALL_THREE_DETECTOR_FOLDS_COMPLETE',flush=True)
if __name__=='__main__':main()
