"""Focused baseline audit. Diagnostic training only; published weights stay frozen."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import experiment as e
from models import DefectHead,trunk_forward

BASE=Path(__file__).resolve().parent
AUDIT=BASE/'baseline_audit';AUDIT.mkdir(exist_ok=True)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class FeatureGuard:
    def __init__(self,array,forbidden):self.array=array;self.forbidden=set(forbidden);self.reads=[]
    def __getitem__(self,key):
        assert isinstance(key,tuple) and len(key)==2
        ids=np.asarray(key[1]).reshape(-1).astype(int)
        assert not(self.forbidden&set(ids.tolist())), 'TRAINING_FUNCTION_READ_TEST_FEATURES'
        self.reads.extend(ids.tolist())
        return self.array[key]

def main():
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    rows=e.manifest();train=e.ids_for(rows,'train');validation=e.ids_for(rows,'validation');test=e.ids_for(rows,'test')
    checkpoint=BASE/'results/classifiers/global/head.pt'
    monitored=[checkpoint,BASE/'results/selection_frozen.json',BASE/'results/test_predictions.csv',BASE/'results/test_metrics.csv']
    before={str(p.relative_to(BASE)):digest(p) for p in monitored}
    data=torch.load(checkpoint,map_location='cpu',weights_only=True);checks={}
    checks['checkpoint_train_rows_exactly_train600']=data['train_rows']==train.tolist()
    checks['checkpoint_validation_rows_exactly_validation200']=data['validation_rows']==validation.tolist()
    checks['no_test_rows_in_train_or_validation']=not(set(test)&set(data['train_rows']+data['validation_rows']))
    checks['no_specimen_crosses_split']=not({rows[i]['object_name'] for i in train}&{rows[i]['object_name'] for i in test}) and not({rows[i]['object_name'] for i in validation}&{rows[i]['object_name'] for i in test})
    weight_hash=digest(BASE/'weights/resnet18-f37072fd.pth')
    checks['initial_checkpoint_is_exact_official_ImageNet_weight']=weight_hash=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    checks['global_layer4_really_changed']=data['layer4_weight_delta_l2']>0
    with (BASE/'results/classifiers/global/training.csv').open(encoding='utf-8-sig',newline='') as f:history=list(csv.DictReader(f))
    best=max(history,key=lambda r:(float(r['validation_auroc']),-float(r['validation_log_loss'])))
    checks['best_epoch_selected_from_validation_only']=int(best['epoch'])==11 and data['epochs_run']==18
    e.seed(42);resnet=e.make_resnet().cuda().eval()
    state_before={k:v.detach().cpu().clone() for k,v in resnet.state_dict().items()}
    rgb=np.load(BASE/'cache/rgb_uint8.npy',mmap_mode='r')
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    with torch.no_grad():
        batch=torch.from_numpy(np.array(rgb[test[:2]])).cuda().float()/255
        _=trunk_forward(resnet,(batch-mean)/std)
    checks['test_forward_changes_no_pretrained_weights_or_BN_buffers']=all(torch.equal(state_before[k],v.cpu()) for k,v in resnet.state_dict().items())
    checks['test_forward_accumulates_no_gradients']=all(p.grad is None for p in resnet.parameters())
    del resnet;torch.cuda.empty_cache()
    e.seed(42);initial=DefectHead(e.make_resnet());features=np.load(BASE/'cache/trunk_original_flip.npy',mmap_mode='r')
    y=np.array([int(r['image_anomaly']) for r in rows]);changed=y.copy();changed[test]=1-changed[test]
    states=[];reads=[];probe_histories=[]
    for name,target in [('original_test_labels',y),('flipped_test_labels',changed)]:
        guard=FeatureGuard(features,test)
        # Execute the original baseline fitting function, not a separately rewritten loss.
        fitted=e.fit_head(initial,guard,train,validation,target,1,.0002,7,'isolation_probe/'+name,AUDIT/'diagnostic_training'/name)
        states.append({k:v.cpu().clone() for k,v in fitted.state_dict().items()})
        reads.append({'probe':name,'feature_read_count':len(guard.reads),'unique_train_features_read':len(set(guard.reads)&set(train)),'unique_validation_features_read':len(set(guard.reads)&set(validation)),'test_features_read':len(set(guard.reads)&set(test))})
        with (AUDIT/'diagnostic_training'/name/'training.csv').open(encoding='utf-8-sig',newline='') as f:probe_histories.append(list(csv.DictReader(f)))
        del fitted
    max_delta=max(float((states[0][k].float()-states[1][k].float()).abs().max()) for k in states[0])
    checks['flipping_every_test_label_changes_no_one_epoch_parameter']=all(torch.equal(states[0][k],states[1][k]) for k in states[0])
    checks['flipping_test_labels_changes_no_train_or_validation_loss']=probe_histories[0]==probe_histories[1]
    checks['guard_observed_zero_test_feature_reads']=all(r['test_features_read']==0 for r in reads)
    checks['published_model_selection_and_test_outputs_unchanged']=before=={str(p.relative_to(BASE)):digest(p) for p in monitored}
    all_rows=[]
    for i,r in enumerate(rows):all_rows.append({'row':i,**r,'used_for_baseline_gradient_updates':int(i in set(train)),'used_for_checkpoint_and_threshold_selection':int(i in set(validation)),'used_only_for_final_metrics_in_this_run':int(i in set(test))})
    e.write(AUDIT/'baseline_all_row_usage.csv',all_rows)
    test_predictions=e.read(BASE/'results/test_predictions.csv');baseline_predictions=[r for r in test_predictions if r['candidate']=='global']
    validation_predictions=[r for r in e.read(BASE/'results/validation_predictions.csv') if r['candidate']=='global']
    e.write(AUDIT/'baseline_test_predictions.csv',baseline_predictions);e.write(AUDIT/'baseline_validation_predictions.csv',validation_predictions)
    selection=e.load(BASE/'results/selection_frozen.json');ci=e.load(BASE/'results/specimen_bootstrap_confidence_intervals.json')
    report={'focused_checks_passed':all(checks.values()),'checks':checks,'initial_weight_sha256':weight_hash,'baseline_checkpoint_sha256':digest(checkpoint),
        'best_epoch':int(best['epoch']),'epochs_run':data['epochs_run'],'best_validation_log_loss':float(best['validation_log_loss']),
        'layer4_weight_delta_l2':data['layer4_weight_delta_l2'],'diagnostic_training':{'purpose':'one-epoch deterministic isolation probe, not a new research baseline; original frozen weights unchanged',
            'called_function':'experiment.fit_head','test_label_change':'flip all200 test labels while holding train/validation labels fixed','guard_reads':reads,'maximum_parameter_change_between_probes':max_delta,
            'state_hashes':[state_digest(s) for s in states]},
        'published_artifact_hashes':before,'validation':selection['global'],'test':next(r for r in e.read(BASE/'results/test_metrics.csv') if r['candidate']=='global'),
        'bootstrap_intervals':ci['by_model']['global'],
        'pretraining_scope':{'uses_pretraining':True,'pretraining_dataset':'official ImageNet1K','uses_previous_Motor_finetuned_weights':False,
            'cannot_claim':'No exhaustive intersection audit against every original ImageNet training photograph was performed; absence of any possible source pretraining exposure is not proven.'},
        'historical_exposure':e.load(BASE/'results/historical_exposure_disclosure.json'),
        'physical_identity_scope':'Specimen grouping follows official object_name. A repeated numeric suffix across Good/NG names is not treated as proof they are the same physical unit; raw provenance beyond official identifiers was not independently audited.'}
    save(AUDIT/'baseline_focused_audit.json',report)
    print('BASELINE_FOCUSED_AUDIT',json.dumps(report,ensure_ascii=False),flush=True)
    assert report['focused_checks_passed']

if __name__=='__main__':main()
