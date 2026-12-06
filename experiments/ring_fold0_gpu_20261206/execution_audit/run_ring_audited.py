"""Execute the supplied entry point with observational guards, no recipe edits."""
from pathlib import Path
import collections, csv, hashlib, json, os, runpy, subprocess, sys, time
import torch

BASE=Path(__file__).resolve().parent;STUDY=BASE/'ring_fold0_20261206'
pre=json.loads((STUDY/'audit/preflight.json').read_text(encoding='utf-8'))
root=Path(pre['root']);audit=STUDY/'audit'
assert not (root/'fold0_local').exists()
sys.path.insert(0,str(root))
import ring_local as r
torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
started=time.time();phase='setup';model=None;threshold_frozen=False
reads=collections.Counter();steps=0;losses=[];mask_rows=[];train_samples=[];features=[];reviews=[]
events=(audit/'training_events.jsonl').open('x',encoding='utf-8')
def emit(kind,**kw):
    events.write(json.dumps({'event':kind,'seconds':time.time()-started,**kw},ensure_ascii=False)+'\n');events.flush()
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
with (root/'fold0_initial/initial.csv').open() as f:rows=list(csv.DictReader(f))
by_path={(root/'data'/rr['img_path']).resolve():rr for rr in rows}
masks={(root/'data'/rr['mask_path']).resolve() for rr in rows if rr['mask_path']}
real_open=r.Image.open
def image_open(path,*a,**kw):
    p=Path(path).resolve() if isinstance(path,(str,Path)) else None
    if p in by_path:
        row=by_path[p];reads[(phase,row['split'])]+=1
        if phase in ['train_detector','fit_crop_head']:assert row['split']=='fit'
        if phase=='calibrate':assert row['split']=='val' and row['image_anomaly']=='0'
        if phase=='held_inference':assert row['split']=='held' and row['review']=='1' and threshold_frozen
    elif p in masks:
        assert phase=='fit_boxes',phase
        reads[(phase,'mask')]+=1
    return real_open(path,*a,**kw)
r.Image.open=image_open
real_boxes=r.boxes
def boxes(row):
    global phase
    phase='fit_boxes';assert row['split']=='fit'
    mask_rows.append(row['img_path']);return real_boxes(row)
r.boxes=boxes
real_sample=r.sample
def sample(row,*a,**kw):
    global phase
    phase='train_detector';assert row['split']=='fit'
    train_samples.append(row['img_path']);return real_sample(row,*a,**kw)
r.sample=sample
real_detector=r.detector
def detector(*a,**kw):
    global model
    model=real_detector(*a,**kw)
    emit('detector_initialized',trainable_parameters=[n for n,p in model.named_parameters() if p.requires_grad])
    def hook(mod,inputs,output):
        if mod.training:
            assert phase=='train_detector'
            assert all(not m.training for m in mod.modules() if isinstance(m,torch.nn.BatchNorm2d))
            record={k:float(v.detach().cpu()) for k,v in output.items()};losses.append(record)
    model.register_forward_hook(hook);return model
r.detector=detector
real_step=torch.optim.AdamW.step
def step(self,*a,**kw):
    global steps
    assert phase=='train_detector'
    result=real_step(self,*a,**kw);steps+=1
    if steps%80==0:emit('optimizer_progress',steps=steps,last_losses=losses[-1])
    return result
torch.optim.AdamW.step=step
source=r.__file__
def tracer(frame,event,arg):
    global phase,threshold_frozen
    if frame.f_code.co_filename!=source:return None
    name=frame.f_code.co_name
    if name=='features' and event=='call':
        phase='fit_crop_head';row=frame.f_locals['row'];assert row['split']=='fit'
        features.append({'path':row['img_path'],'label':row['image_anomaly']})
    if name=='main' and event=='line' and 'threshold' in frame.f_locals and not threshold_frozen:
        threshold_frozen=True
        emit('threshold_frozen_before_held',threshold=float(frame.f_locals['threshold']),detector_sha256=sha(root/'fold0_local/detector.pt'),head_sha256=sha(root/'fold0_local/crop_head.npz'))
    if name=='review_score' and event=='call':
        row=frame.f_locals['row']
        if row['split']=='held':
            assert threshold_frozen and row['review']=='1';phase='held_inference'
        else:
            assert row['split']=='val' and row['image_anomaly']=='0' and not threshold_frozen;phase='calibrate'
        reviews.append({'path':row['img_path'],'split':row['split']})
    if name=='review_score' and event=='return':
        emit('review_score',path=frame.f_locals['row']['img_path'],split=frame.f_locals['row']['split'],score=arg)
    return tracer
original_run=subprocess.run
def supplied_child(args,*a,**kw):
    emit('supplied_entry_child',args=[str(v) for v in args])
    assert args==[sys.executable,'-u','ring_local.py'], 'Initial/data must be reused without retraining or downloads'
    sys.settrace(tracer)
    try:r.main()
    finally:sys.settrace(None)
    return subprocess.CompletedProcess(args,0)
subprocess.run=supplied_child
emit('start',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,threads=torch.get_num_threads(),cudnn_benchmark=torch.backends.cudnn.benchmark,initial_retrained=False)
status='failed'
try:
    runpy.run_path(str(root/'run_gpu.py'),run_name='__main__')
    assert steps==12*((len(set(train_samples))+1)//2)
    assert len(features)>0 and sum(v['split']=='held' for v in reviews)==40
    assert sum(v['split']=='val' for v in reviews)==40
    status='complete'
finally:
    frozen=json.loads((audit/'frozen_files_sha256.json').read_text())
    changed=[k for k,v in frozen.items() if sha(root/k)!=v]
    result={'status':status,'duration_seconds':time.time()-started,'optimizer_steps':steps,'training_images_unique':len(set(train_samples)),'training_image_visits':len(train_samples),'mask_rows':len(mask_rows),'crop_feature_pairs':len(features),'crop_feature_rows':features,'review_rows':reviews,'image_reads':{f'{a}/{b}':v for (a,b),v in reads.items()},'losses':losses,'threshold_frozen_before_held':threshold_frozen,'original_input_files_changed':changed,'note':'Source entry point and ring_local.main executed unchanged; wrapper guards and observations add training synchronization but do not change the recipe. CPU initial reused. Timing runs separately without this instrumentation.'}
    (audit/'training_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    emit('finish',status=status,steps=steps,changed_inputs=changed);events.close()
    assert not changed,changed
print('AUDITED_RING_GPU_COMPLETE',steps,flush=True)
