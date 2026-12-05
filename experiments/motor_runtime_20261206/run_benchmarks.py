"""18 independent warmed jobs: three folds x three repeats x A/B in alternating order."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 files=[BASE/'benchmark_worker.py',BASE/'runtime_models.py'];expected={p.name:sha(p) for p in files};frozen={'source_code_sha256':expected,'job_order_each_fold':[['A',1],['B',1],['B',2],['A',2],['A',3],['B',3]],'pilot_outputs_excluded':True,'formal_batch_size':1,'note':'Batch16-prefix/32-head duplicate-image numeric diagnostic is not used in formal timing.'};freeze=BASE/'execution_code_frozen.json'
 if freeze.exists():assert json.loads(freeze.read_text(encoding='utf-8'))==frozen
 else:freeze.write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
 status=[]
 for fold in range(3):
  for path,repeat in frozen['job_order_each_fold']:
   name=f'fold{fold}_{path}_repeat{repeat}';out=BASE/'runs'/name
   assert all(sha(p)==expected[p.name] for p in files),'Execution source changed mid-benchmark'
   if (out/'timing.json').exists():print('COMPLETED_JOB_RETAINED',name,flush=True);continue
   assert not out.exists(),'Partial output must be preserved, not overwritten';print('START_RUNTIME_JOB',name,flush=True);started=time.perf_counter()
   cmd=[sys.executable,'-u',str(BASE/'benchmark_worker.py'),'--config',str(BASE/f'configs/fold{fold}.json'),'--path',path,'--repeat',str(repeat),'--out',str(out)]
   with (BASE/(name+'.log')).open('w',encoding='utf-8') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6'})
   status.append({'name':name,'fold':fold,'path':path,'repeat':repeat,'exit_code':r.returncode,'whole_process_wall_seconds':time.perf_counter()-started,'command':cmd});(BASE/'job_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print('END_RUNTIME_JOB',name,r.returncode,status[-1]['whole_process_wall_seconds'],flush=True)
   if r.returncode:raise SystemExit(r.returncode)
 print('ALL_18_RUNTIME_JOBS_COMPLETE',flush=True)
if __name__=='__main__':main()
