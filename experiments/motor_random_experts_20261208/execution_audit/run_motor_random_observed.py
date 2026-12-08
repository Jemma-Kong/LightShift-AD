"""Execute the received control unchanged, guarding warm start, roles and cutoff."""
from pathlib import Path
import collections,csv,hashlib,json,os,runpy,sys,time
import numpy as np
import torch

BASE=Path(__file__).resolve().parent;S=BASE/'motor_random_20261208'
pre=json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))
pack=Path(pre['pack']);study=Path(pre['study']);out=S/'results'
assert not out.exists();sys.path.insert(0,str(pack))
import experiment as e
import models as m
torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def tensor_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
rows=read(pack/'manifest_1000.csv');truth=np.array([int(r['image_anomaly']) for r in rows]);routes=read(pack/'routes.csv')
roles={role:np.array([i for i,r in enumerate(rows) if r['role']==role]) for role in ['train','validation','test']}
mapping={seed:{r['img_path']:int(r['group']) for r in routes if int(r['seed'])==seed} for seed in [17,29,43]}
groups={seed:np.array([mapping[seed][r['img_path']] for r in rows]) for seed in mapping}
expected={(seed,g,role):ids[groups[seed][ids]==g] for seed in mapping for g in [0,1] for role,ids in roles.items()}
original_head=torch.load(study/'results/classifiers/global/head.pt',map_location='cpu',weights_only=True)['state_dict']
global_hash=tensor_hash(original_head)
context={'seed':None,'group':None,'mode':'idle','in_fit':False,'allowed':set()}
state={'status':'running','heads':[],'thresholds':{},'feature_reads':collections.Counter(),'optimizer_steps':0,'metrics':[]}
events=(S/'audit/events.jsonl').open('x',encoding='utf-8');started=time.perf_counter()
def emit(event,**kw):
    events.write(json.dumps({'event':event,'seconds':time.perf_counter()-started,**kw},ensure_ascii=False)+'\n');events.flush()
def readonly_study(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    mode=args[1];writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or(mode is None and len(args)>2 and args[2]&(os.O_WRONLY|os.O_RDWR))
    if writing:assert not Path(os.fsdecode(args[0])).resolve().is_relative_to(study),'Original Motor study write forbidden'
sys.addaudithook(readonly_study)
class GuardedFeatures(np.ndarray):
    def __array_finalize__(self,obj):pass
    def __getitem__(self,key):
        assert isinstance(key,tuple) and len(key)==2,key
        ids=set(np.atleast_1d(key[1]).astype(int).tolist())
        assert context['mode'] in ['train','validation','test'] and ids<=context['allowed'],(context.copy(),ids)
        if context['mode']=='test':assert str(context['seed']) in state['thresholds'] and not context['in_fit']
        if context['in_fit']:assert context['mode']!='test'
        k=f"{context['seed']}/{context['group']}/{context['mode']}";state['feature_reads'][k]+=len(ids)
        return super().__getitem__(key)
original_load=np.load
def load_features(file,*aa,**kw):
    result=original_load(file,*aa,**kw)
    if isinstance(file,(str,Path)) and Path(file).resolve()==(study/'cache/trunk_original_flip.npy').resolve():
        assert kw.get('mmap_mode')=='r' and not result.flags.writeable
        result=result.view(GuardedFeatures)
    return result
np.load=load_features
original_predict=m.predict_head;validation_scores={};test_scores={}
def predict(net,features,ids,device='cuda'):
    seed=context['seed'];ids=np.asarray(ids)
    if context['in_fit']:group=context['group'];role='validation'
    else:
        seed,group=net._audit_identity
        role='validation' if set(ids.tolist())<=set(roles['validation'].tolist()) else 'test'
    assert np.array_equal(ids,expected[seed,group,role]),(seed,group,role)
    if role=='test':
        assert not context['in_fit'] and str(seed) in state['thresholds']
        threshold=json.loads((out/str(seed)/'threshold.json').read_text())['validation_threshold']
        assert threshold==state['thresholds'][str(seed)]['threshold']
    before=context.copy();context.update(seed=seed,group=group,mode=role,allowed=set(ids.tolist()))
    try:scores=original_predict(net,features,ids,device)
    finally:context.clear();context.update(before)
    if not context['in_fit']:
        (validation_scores if role=='validation' else test_scores)[seed,group]=(ids.copy(),scores.copy())
        emit('postfit_prediction',seed=seed,group=group,role=role,rows=ids.tolist())
    return scores
m.predict_head=predict;e.predict_head=predict
original_fit=e.fit_head
def fit(initial,features,tr,vi,y,epochs,lr,patience,label,folder):
    seed=int(folder.parent.name);group=int(folder.name)
    assert seed in mapping and group in [0,1] and epochs==15 and lr==.0001 and patience==5
    assert np.array_equal(tr,expected[seed,group,'train']) and np.array_equal(vi,expected[seed,group,'validation'])
    assert np.array_equal(y,truth) and tensor_hash(initial.state_dict())==global_hash
    context.update(seed=seed,group=group,mode='train',allowed=set(tr.tolist()),in_fit=True)
    before=state['optimizer_steps'];emit('fit_start',seed=seed,group=group,train=tr.tolist(),validation=vi.tolist(),global_tensor_sha256=global_hash)
    head=original_fit(initial,features,tr,vi,y,epochs,lr,patience,label,folder)
    context.update(mode='idle',allowed=set(),in_fit=False)
    ck=torch.load(folder/'head.pt',map_location='cpu',weights_only=True)
    assert ck['train_rows']==tr.tolist() and ck['validation_rows']==vi.tolist()
    assert state['optimizer_steps']-before==ck['epochs_run']*((len(tr)+15)//16)
    assert ck['layer4_weight_delta_l2']>0
    assert all(torch.equal(value,original_head[name]) for name,value in ck['state_dict'].items() if name.endswith(('running_mean','running_var','num_batches_tracked')))
    head._audit_identity=(seed,group)
    item={'seed':seed,'group':group,'optimizer_steps':state['optimizer_steps']-before,'checkpoint_sha256':sha(folder/'head.pt'),'checkpoint_metadata':{k:v for k,v in ck.items() if k!='state_dict'},'initial_tensor_sha256':global_hash,'BN_buffers_equal_global':True}
    state['heads'].append(item);emit('fit_done',seed=seed,group=group,epochs=ck['epochs_run'],steps=item['optimizer_steps'])
    return head
e.fit_head=fit
original_step=torch.optim.AdamW.step
def step(self,*aa,**kw):
    assert context['in_fit'] and context['mode']=='train'
    value=original_step(self,*aa,**kw);state['optimizer_steps']+=1;return value
torch.optim.AdamW.step=step
original_forward=m.DefectHead.forward
def forward(self,x):
    if self.training:
        assert context['in_fit'] and context['mode']=='train'
        assert all(not module.training for module in self.modules() if isinstance(module,torch.nn.BatchNorm2d))
    return original_forward(self,x)
m.DefectHead.forward=forward
original_select=e.select_threshold
def select(y,scores):
    seed=context['seed'];assert not context['in_fit'] and str(seed) not in state['thresholds']
    assert np.array_equal(y,truth[roles['validation']])
    expected_scores=np.empty(len(rows))
    for group in [0,1]:
        ii,ss=validation_scores[seed,group];expected_scores[ii]=ss
    assert np.array_equal(scores,expected_scores[roles['validation']])
    value=original_select(y,scores)
    state['thresholds'][str(seed)]={'threshold':value,'validation_rows':roles['validation'].tolist(),'head_sha256':[sha(out/str(seed)/str(g)/'head.pt') for g in [0,1]],'frozen_before_test':True}
    emit('threshold_frozen',seed=seed,threshold=value,head_sha256=state['thresholds'][str(seed)]['head_sha256'])
    return value
e.select_threshold=select
original_metrics=e.metrics
def metrics(y,scores,threshold):
    seed=context['seed'];assert np.array_equal(y,truth[roles['test']]) and threshold==state['thresholds'][str(seed)]['threshold']
    expected_scores=np.empty(len(rows))
    for group in [0,1]:ii,ss=test_scores[seed,group];expected_scores[ii]=ss
    assert np.array_equal(scores,expected_scores[roles['test']])
    result=original_metrics(y,scores,threshold);state['metrics'].append({'seed':seed,**result});return result
e.metrics=metrics
sys.argv=[str(pack/'run_control.py'),'--study',str(study),'--out',str(out)]
emit('start',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,threads=torch.get_num_threads(),source_sha256=sha(pack/'run_control.py'))
try:
    runpy.run_path(str(pack/'run_control.py'),run_name='__main__')
    assert len(state['heads'])==6 and len(state['metrics'])==3 and len(state['thresholds'])==3
    state['status']='complete'
except BaseException:
    state['status']='failed';raise
finally:
    changed=[name for name,digest in pre['frozen_original_files'].items() if sha(study/name)!=digest]
    source_changed=[name for name,digest in pre['input_source_hashes'].items() if sha(pack/name)!=digest]
    state.update(duration_seconds=time.perf_counter()-started,original_files_changed=changed,input_source_changed=source_changed,global_initial_tensor_sha256=global_hash)
    (S/'audit/execution.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    emit('finish',status=state['status'],steps=state['optimizer_steps'],original_changed=changed,input_changed=source_changed);events.close()
    assert not changed and not source_changed
print('MOTOR_RANDOM_ALL3_COMPLETE',json.dumps(state['metrics']),flush=True)
