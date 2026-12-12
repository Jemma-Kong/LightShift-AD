"""Observe unchanged stage code; guard train/val/held roles and immutable data."""
from pathlib import Path
import argparse,collections,csv,hashlib,importlib,json,os,runpy,subprocess,sys,time
import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',required=True);a=p.parse_args()
root=a.root.resolve();fold=int(root.name.removeprefix('fold'));S=root.parents[1];BASE=S.parent
audit=S/'audit'/f'fold{fold}';audit.mkdir(exist_ok=True)
stage=Path(a.stage).stem
assert stage in ['ring_initial','ring_local','time_ring']
sys.path.insert(0,str(root));torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
r=importlib.import_module(stage)
with (root/f'Ring_fold{fold}.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
started=time.time();phase='setup';state={'status':'running','stage':stage,'fold':fold,'reads':{},'steps':0}
events=(audit/f'{stage}_events.jsonl').open('x',encoding='utf-8')
def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
def emit(event,**kw):
    events.write(json.dumps({'event':event,'seconds':time.time()-started,**kw},ensure_ascii=False)+'\n');events.flush()
def file_guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    mode=args[1];writing=(isinstance(mode,str) and any(v in mode for v in 'wax+')) or (mode is None and len(args)>2 and args[2]&(os.O_WRONLY|os.O_RDWR))
    if writing:
        path=Path(os.fsdecode(args[0])).resolve()
        assert not path.is_relative_to(root/'data') and not path.is_relative_to(root/'weights'),'Original hardlinked data/weight write forbidden'
sys.addaudithook(file_guard)
emit('start',stage=stage,fold=fold,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,threads_initial=torch.get_num_threads())

if stage=='ring_initial':
    assert not (root/f'fold{fold}_initial').exists()
    ids={s:np.array([i for i,row in enumerate(rows) if row['split']==s]) for s in ['fit','val','held']}
    seen={'train':set(),'val':set()};counts=collections.Counter();context={'mode':'train'}
    class GuardedFeatures(np.ndarray):
        def __array_finalize__(self,obj):pass
        def __getitem__(self,key):
            assert isinstance(key,tuple) and len(key)==2,key
            selected=np.atleast_1d(key[1]).astype(int).tolist()
            role=context['mode'];allowed=set(ids['fit' if role=='train' else 'val'].tolist())
            assert set(selected)<=allowed,(role,selected)
            counts[role]+=len(selected);seen[role].update(selected)
            return super().__getitem__(key)
    trunk_calls=0;real_trunk=r.trunk_forward
    def trunk(net,x):
        global trunk_calls
        assert not net.training and not torch.is_grad_enabled()
        assert all(not m.training for m in net.modules() if isinstance(m,torch.nn.BatchNorm2d))
        trunk_calls+=1
        if trunk_calls%10==0:
            print('FROZEN_TRUNK_BATCHES',trunk_calls,'/76',flush=True)
        return real_trunk(net,x)
    r.trunk_forward=trunk
    original_fit=r.e.fit_head
    def fit(initial,features,train_ids,val_ids,y,*args,**kw):
        global phase
        assert np.array_equal(train_ids,ids['fit']) and np.array_equal(val_ids,ids['val'])
        phase='head_fit';guarded=features.view(GuardedFeatures)
        original_predict=r.e.predict_head
        def predict(net,ff,ii):
            assert set(np.asarray(ii).tolist())<=set(ids['val'].tolist())
            previous=context['mode'];context['mode']='val'
            try:return original_predict(net,ff,ii)
            finally:context['mode']=previous
        r.e.predict_head=predict
        try:head=original_fit(initial,guarded,train_ids,val_ids,y,*args,**kw)
        finally:r.e.predict_head=original_predict
        phase='post_fit'
        state.update(feature_access_counts=dict(counts),train_feature_rows=sorted(seen['train']),val_feature_rows=sorted(seen['val']))
        emit('head_fit_complete',**{k:state[k] for k in ['feature_access_counts','train_feature_rows','val_feature_rows']})
        return head
    r.e.fit_head=fit
    real_step=torch.optim.AdamW.step
    def step(self,*args,**kw):
        assert phase=='head_fit' and context['mode']=='train'
        value=real_step(self,*args,**kw);state['steps']+=1;return value
    torch.optim.AdamW.step=step
    original_threshold=r.e.select_threshold
    def threshold(y,scores):
        global phase
        assert phase=='post_fit' and np.array_equal(y,[int(rows[i]['image_anomaly']) for i in ids['val']])
        value=original_threshold(y,scores);phase='threshold_frozen';state['threshold']=value
        emit('initial_threshold_frozen',threshold=value,head_sha256=sha(root/f'fold{fold}_initial/training/head.pt'))
        return value
    r.e.select_threshold=threshold
    original_select=r.select_review
    def select(rr):
        assert phase=='threshold_frozen' and all(row['split']=='held' for row in rr)
        selected=original_select(rr)
        clone=[{**row,'image_anomaly':str(1-int(row['image_anomaly'])),'object_anomaly':'counterfactual','mask_path':'forbidden_gt'} for row in rr]
        assert selected==original_select(clone),'Held labels affected routing'
        state['routing_counterfactual_label_invariance']=True;return selected
    r.select_review=select

elif stage=='ring_local':
    assert not (root/f'fold{fold}_local').exists()
    reads=collections.Counter();losses=[];sample_paths=[];feature_rows=[];review_rows=[];mask_paths=[];threshold_frozen=False
    by_path={(root/'data'/row['img_path']).resolve():row for row in rows}
    mask_set={(root/'data'/row['mask_path']).resolve() for row in rows if row['mask_path']}
    image_open=r.Image.open
    def opening(path,*args,**kw):
        pp=Path(path).resolve() if isinstance(path,(str,Path)) else None
        if pp in by_path:
            row=by_path[pp];reads[(phase,row['split'])]+=1
            if phase in ['train_detector','fit_crop_head']:assert row['split']=='fit'
            elif phase=='calibrate':assert row['split']=='val' and row['image_anomaly']=='0'
            elif phase=='held_inference':assert row['split']=='held' and threshold_frozen
            else:raise AssertionError(('Unexpected image read',phase,str(pp)))
        elif pp in mask_set:
            assert phase=='fit_boxes';reads[(phase,'mask')]+=1
        return image_open(path,*args,**kw)
    r.Image.open=opening
    real_boxes=r.boxes
    def boxes(row):
        global phase
        phase='fit_boxes';assert row['split']=='fit';mask_paths.append(row['img_path']);return real_boxes(row)
    r.boxes=boxes
    real_sample=r.sample
    def sample(row,*args,**kw):
        global phase
        phase='train_detector';assert row['split']=='fit';sample_paths.append(row['img_path']);return real_sample(row,*args,**kw)
    r.sample=sample
    original_detector=r.detector
    def detector(*args,**kw):
        net=original_detector(*args,**kw)
        def hook(mod,inputs,output):
            if mod.training:
                assert phase=='train_detector'
                assert all(not m.training for m in mod.modules() if isinstance(m,torch.nn.BatchNorm2d))
                losses.append({k:float(v.detach().cpu()) for k,v in output.items()})
        net.register_forward_hook(hook);return net
    r.detector=detector
    real_step=torch.optim.AdamW.step
    def step(self,*args,**kw):
        assert phase=='train_detector';value=real_step(self,*args,**kw);state['steps']+=1
        if state['steps']%80==0:emit('optimizer_progress',steps=state['steps'],losses=losses[-1])
        return value
    torch.optim.AdamW.step=step
    def trace(frame,event,arg):
        global phase,threshold_frozen
        if frame.f_code.co_filename!=r.__file__:return None
        name=frame.f_code.co_name
        if name=='features' and event=='call':
            phase='fit_crop_head';row=frame.f_locals['row'];assert row['split']=='fit';feature_rows.append(row['img_path'])
        if name=='main' and event=='line' and 'threshold' in frame.f_locals and not threshold_frozen:
            threshold_frozen=True;state['threshold']=float(frame.f_locals['threshold'])
            emit('crop_threshold_frozen_before_held',threshold=state['threshold'],detector_sha256=sha(root/f'fold{fold}_local/detector.pt'),head_sha256=sha(root/f'fold{fold}_local/crop_head.npz'))
        if name=='review_score' and event=='call':
            row=frame.f_locals['row']
            if row['split']=='held':assert threshold_frozen and row['review']=='1';phase='held_inference'
            else:assert row['split']=='val' and row['image_anomaly']=='0' and not threshold_frozen;phase='calibrate'
            review_rows.append({'path':row['img_path'],'split':row['split']})
        if name=='review_score' and event=='return':emit('review_score',path=frame.f_locals['row']['img_path'],split=frame.f_locals['row']['split'],score=arg)
        return trace

else:
    assert not (root/f'fold{fold}_timing').exists()
    original_run=subprocess.run;commands=[]
    def launch(args,*aa,**kw):
        assert Path(args[1])==root/'benchmark_worker.py'
        command=[args[0],str(BASE/'guarded_ring_worker.py'),'--worker',args[1],*args[2:]]
        commands.append(command);emit('worker',command=command)
        return original_run(command,*aa,**kw)
    subprocess.run=launch

try:
    if stage=='ring_local':sys.settrace(trace)
    r.main()
    sys.settrace(None)
    if stage=='ring_initial':
        ckpt=torch.load(root/f'fold{fold}_initial/training/head.pt',map_location='cpu',weights_only=True)
        assert ckpt['train_rows']==ids['fit'].tolist() and ckpt['validation_rows']==ids['val'].tolist()
        assert state['steps']==ckpt['epochs_run']*20
        state.update(checkpoint_metadata={k:v for k,v in ckpt.items() if k!='state_dict'},frozen_trunk_calls=trunk_calls,threads_actual=torch.get_num_threads())
    elif stage=='ring_local':
        n=sum(row['split']=='fit' and row['detectable'].lower()!='false' for row in rows)
        assert state['steps']==12*((n+1)//2) and len(sample_paths)==12*n
        assert sum(row['split']=='held' for row in review_rows)==40 and sum(row['split']=='val' for row in review_rows)==sum(row['split']=='val' and row['image_anomaly']=='0' for row in rows)
        state.update(reads={f'{x}/{y}':v for (x,y),v in reads.items()},losses=losses,samples=sample_paths,crop_fit_paths=feature_rows,review_rows=review_rows,fit_box_rows=mask_paths,threshold_frozen_before_held=threshold_frozen)
    else:state['commands']=commands
    state['status']='complete'
finally:
    sys.settrace(None);state['duration_seconds']=time.time()-started
    frozen=json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))['source_hashes']
    changed=[k for k,v in frozen.items() if sha(S/'run'/k)!=v]
    state['source_files_changed']=changed
    (audit/f'{stage}.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    emit('finish',status=state['status'],steps=state['steps'],changed_source=changed);events.close()
    assert not changed,changed
print('AUDITED_STAGE_COMPLETE',fold,stage,state['duration_seconds'],flush=True)
