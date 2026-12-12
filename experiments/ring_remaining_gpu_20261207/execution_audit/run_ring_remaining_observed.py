"""Execute the original run_remaining entry point with fresh audited children."""
from pathlib import Path
import json,os,runpy,subprocess,sys,time

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
pre=json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))
run=Path(pre['run']);base=Path(pre['base'])
original_run=subprocess.run;commands=[]
def launch(args,*aa,**kw):
    folder=Path(kw['cwd']).resolve();fold=int(folder.name.removeprefix('fold'))
    assert folder.parent==run and args[0]==sys.executable and args[1]=='-u'
    command=[args[0],'-u',str(BASE/'ring_remaining_stage.py'),'--root',str(folder),'--stage',args[2]]
    log=S/'logs'/f'fold{fold}_{Path(args[2]).stem}.log';assert not log.exists()
    item={'fold':fold,'stage':args[2],'command':command,'original_command':args,'cwd':str(folder),'log':str(log),'started':time.time()};commands.append(item)
    print('STAGE_START',fold,args[2],flush=True)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUTF8='1')
    with log.open('x',encoding='utf-8') as f:result=original_run(command,cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT)
    item.update(returncode=result.returncode,finished=time.time());(S/'audit/commands.json').write_text(json.dumps(commands,ensure_ascii=False,indent=2),encoding='utf-8')
    assert result.returncode==0,(fold,args[2],result.returncode)
    print('STAGE_DONE',fold,args[2],flush=True);return result
subprocess.run=launch
sys.argv=[str(run/'run_remaining.py'),'--base',str(base)]
runpy.run_path(str(run/'run_remaining.py'),run_name='__main__')
print('BOTH_REMAINING_FOLDS_COMPLETE',flush=True)
