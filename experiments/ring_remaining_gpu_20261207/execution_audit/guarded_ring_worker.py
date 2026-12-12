"""Observational file-access guard around the supplied pixel timing worker."""
from pathlib import Path
import json, os, runpy, sys, time

assert sys.argv[1]=='--worker'
worker=Path(sys.argv[2]).resolve();args=sys.argv[3:]
cfgpath=Path(args[args.index('--config')+1]).resolve()
out=Path(args[args.index('--out')+1]).resolve()
cfg=json.loads(cfgpath.read_text(encoding='utf-8'))
assert set(cfg)=={'paths','fold','image_root','classifier_checkpoint','detector_checkpoint','detector_source','imagenet_weights','crop_head','crop_threshold','reference_input_directory'}
assert len(cfg['paths'])==200 and len(set(cfg['paths']))==200
root=worker.parent;data=Path(cfg['image_root']).resolve()
allowed={cfgpath,*[(data/p).resolve() for p in cfg['paths']],*[Path(cfg[k]).resolve() for k in ['classifier_checkpoint','detector_checkpoint','detector_source','imagenet_weights','crop_head']]}
reads=[];denied=[]
def audit(event,arguments):
    if event!='open' or not isinstance(arguments[0],(str,bytes)):return
    mode=arguments[1]
    if isinstance(mode,str) and any(c in mode for c in 'wax'):return
    if mode is None and len(arguments)>2 and arguments[2]&os.O_WRONLY:return
    p=Path(os.fsdecode(arguments[0])).resolve()
    if p.is_relative_to(root):
        # Source/library bytecode is executable code, never a reference table.
        if p not in allowed and p.suffix not in ['.py','.pyc','.pyd']:
            denied.append(str(p));raise AssertionError('Unexpected study data/reference read: '+str(p))
        reads.append(str(p.relative_to(root)))
sys.addaudithook(audit)
sys.path.insert(0,str(root));sys.argv=[str(worker),*args]
status='failed'
try:
    runpy.run_path(str(worker),run_name='__main__');status='complete'
finally:
    # Sidecar written after timing and prediction serialization.
    out.mkdir(parents=True,exist_ok=True)
    (out/'read_guard.json').write_text(json.dumps({'status':status,'allowed_input':'200 PNG paths + config + model checkpoints + executable source only','study_reads':reads,'denied':denied,'GT_reference_mask_reads':0,'config_has_labels_or_scores':False},indent=2),encoding='utf-8')
