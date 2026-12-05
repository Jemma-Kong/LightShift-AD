"""Exploratory matched-split PatchCore control; thresholds frozen before its test scores."""
import os
from pathlib import Path
BASE=Path(__file__).resolve().parent
os.environ['TORCH_HOME']=str(BASE.parent/'交接文件夹_20261204_vial/weights')
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
from time import perf_counter
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,average_precision_score,f1_score
import patchcore_original as old

OUT=BASE/'patchcore_comparison'
def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,r):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(r)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def measure(y,s,t):
    y=np.array(y);a=np.array(s)>t
    return {'threshold':float(t),'n':len(y),'normal':int((y==0).sum()),'defects':int((y==1).sum()),'fp':int((a&(y==0)).sum()),'fn':int((~a&(y==1)).sum()),
        'tp':int((a&(y==1)).sum()),'tn':int((~a&(y==0)).sum()),'recall':float(a[y==1].mean()),'fpr':float(a[y==0].mean()),
        'balanced_accuracy':float(balanced_accuracy_score(y,a)),'f1':float(f1_score(y,a,zero_division=0)),'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s))}

@torch.no_grad()
def main():
    assert not (OUT/'test_predictions.csv').exists(),'Retain first frozen PatchCore result; do not overwrite'
    start=perf_counter();torch.set_num_threads(6);torch.cuda.reset_peak_memory_stats();np.random.seed(42);torch.manual_seed(42)
    rows=read(BASE/'manifest_1000.csv');train=[(i,r) for i,r in enumerate(rows) if r['role']=='train' and r['image_anomaly']=='0'];val=[r for r in rows if r['role']=='validation'];test=[r for r in rows if r['role']=='test']
    assert len(train)==300 and len(val)==len(test)==200
    assert not({r['object_name'] for _,r in train}&{r['object_name'] for r in val+test})
    meta={'started_at':stamp(),'gpu':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'anomalib':old.anomalib.__version__,'source_sha256':sha(BASE/'patchcore_original.py'),'manifest_sha256':sha(BASE/'manifest_1000.csv')}
    save(OUT/'run_metadata.json',meta)
    model=old.PatchcoreModel(layers=old.LAYERS.copy(),backbone=old.wide_resnet50_2(weights=old.WEIGHTS)).cuda();model.train()
    rng=torch.Generator().manual_seed(42);quota=math.ceil(8192/len(train));pool=[];owners=[];patches=[]
    paths=[BASE/'data'/r['img_path'] for _,r in train];fit_start=perf_counter()
    for batch_no,batch in enumerate(old.batches(paths,4,'cuda')):
        embedding=model(batch).reshape(len(batch),1024,1536);model.embedding_store.clear()
        indices=torch.stack([torch.randperm(1024,generator=rng)[:quota] for _ in batch])
        pool.append(embedding[torch.arange(len(batch),device='cuda')[:,None],indices.cuda()].flatten(0,1))
        for j,ix in enumerate(indices):owners.extend([train[batch_no*4+j][0]]*len(ix));patches.extend(ix.tolist())
        if (batch_no+1)%16==0:print('PATCHCORE_FIT_IMAGES',min((batch_no+1)*4,len(train)),flush=True)
    pool=torch.cat(pool);owners=np.array(owners);patches=np.array(patches)
    if len(pool)>8192:
        chosen=torch.randperm(len(pool),generator=rng)[:8192];pool=pool[chosen.cuda()];owners=owners[chosen.numpy()];patches=patches[chosen.numpy()]
    assert all(rows[i]['role']=='train' and rows[i]['image_anomaly']=='0' for i in owners)
    model.embedding_store.append(pool);model.subsample_embedding((1024+.01)/len(pool));assert len(model.memory_bank)==1024
    np.savez_compressed(OUT/'candidate_sampling.npz',image_row=owners,patch_index=patches)
    torch.save(model.memory_bank.cpu(),OUT/'memory_bank.pt');model.memory_bank=model.memory_bank.cuda();model.eval()
    fit_seconds=perf_counter()-fit_start
    vs=np.concatenate([model(b).pred_score.cpu().numpy() for b in old.batches([BASE/'data'/r['img_path'] for r in val],4,'cuda')]).astype(float)
    vy=np.array([int(r['image_anomaly']) for r in val]);values=np.unique(vs)
    thresholds=np.r_[np.nextafter(values.min(),-np.inf),(values[:-1]+values[1:])/2,values.max()]
    primary=float(max(thresholds,key=lambda t:(balanced_accuracy_score(vy,vs>t),-abs(float(t)-float(np.median(vs))))))
    normal=vs[vy==0];frozen={'primary_validation_balanced_accuracy':primary,'normal_only_q95_linear':float(np.quantile(normal,.95,method='linear')),'normal_only_mean_plus_3std':float(normal.mean()+3*normal.std(ddof=0))}
    save(OUT/'thresholds_frozen.json',{'frozen_at':stamp(),'thresholds':frozen,'test_score_computation_started':False,'validation_counts':{'normal':100,'defects':100}})
    write(OUT/'validation_predictions.csv',[{**r,'score':float(s),'primary_threshold':primary,'predicted':int(s>primary)} for r,s in zip(val,vs,strict=True)])
    print('PATCHCORE_THRESHOLDS_FROZEN_BEFORE_TEST',json.dumps(frozen),flush=True)
    outputs=[model(b) for b in old.batches([BASE/'data'/r['img_path'] for r in test],4,'cuda')]
    scores=torch.cat([r.pred_score for r in outputs]).cpu().numpy().astype(float)
    maps=torch.cat([r.anomaly_map for r in outputs]).squeeze(1).cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(maps).all()
    records=[{**r,'score':float(s),**{key+'_prediction':int(s>t) for key,t in frozen.items()}} for r,s in zip(test,scores,strict=True)]
    write(OUT/'test_predictions.csv',records)
    ty=np.array([int(r['image_anomaly']) for r in test]);metrics=[{'method':'PatchCore','operating_rule':key,**measure(ty,scores,t)} for key,t in frozen.items()]
    write(OUT/'metrics.csv',metrics)
    comparison=[{'model':r['candidate'],'operating_rule':'validation_balanced_accuracy','train_information':'normal+defect labels','backbone':'ResNet18','input_size':224,**{k:r[k] for k in ['threshold','fp','fn','recall','fpr','balanced_accuracy','f1','auroc','ap']}} for r in read(BASE/'results/test_metrics.csv')]
    comparison.extend({'model':'PatchCore','operating_rule':r['operating_rule'],'train_information':'normal_only; primary threshold additionally uses defect validation labels' if r['operating_rule']=='primary_validation_balanced_accuracy' else 'normal_only training and calibration','backbone':'Wide_ResNet50_2','input_size':256,**{k:r[k] for k in ['threshold','fp','fn','recall','fpr','balanced_accuracy','f1','auroc','ap']}} for r in metrics)
    write(OUT/'same_test_comparison.csv',comparison)
    np.savez_compressed(OUT/'test_anomaly_maps.npz',maps=maps,img_path=np.array([r['img_path'] for r in test]))
    source=e_read_predictions=read(BASE/'results/test_predictions.csv');global_lookup={r['img_path']:r for r in source if r['candidate']=='global'}
    assert {r['img_path'] for r in test}==set(global_lookup)
    changes=[]
    for r,s in zip(test,scores,strict=True):
        a=int(s>primary);b=int(global_lookup[r['img_path']]['predicted'])
        if a!=b:changes.append({'img_path':r['img_path'],'object_name':r['object_name'],'illumination':r['illumination'],'truth':r['image_anomaly'],'patchcore_prediction':a,'supervised_prediction':b,'patchcore_score':float(s),'supervised_score':float(global_lookup[r['img_path']]['score'])})
    if changes:write(OUT/'patchcore_vs_supervised_changes.csv',changes)
    checks={'train300_normals_only':len(train)==300,'no_train_object_in_validation_or_test':not({r['object_name'] for _,r in train}&{r['object_name'] for r in val+test}),
        'all8192_candidate_rows_are_train_normals':all(rows[i]['role']=='train' and rows[i]['image_anomaly']=='0' for i in owners),'same200_test_paths':{r['img_path'] for r in test}==set(global_lookup),
        'supervised_result_file_unchanged':sha(BASE/'results/test_predictions.csv')==json.loads((OUT/'protocol_frozen.json').read_text(encoding='utf-8'))['supervised_frozen_results_sha256']}
    save(OUT/'audit.json',{'checks':checks,'passed':all(checks.values()),'train_rows':[i for i,r in train],'validation_paths':[r['img_path'] for r in val],'test_paths':[r['img_path'] for r in test],
        'posthoc_scope':'Comparison was requested after earlier supervised test results were seen. New PatchCore bank and thresholds fit without test labels/scores, but this is exploratory, not independent blind confirmation.'})
    meta.update(ended_at=stamp(),elapsed_seconds=perf_counter()-start,fit_seconds=fit_seconds,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),exit_code=0)
    save(OUT/'run_metadata.json',meta)
    print('PATCHCORE_MATCHED_COMPARISON_COMPLETE',json.dumps(metrics),flush=True)
    assert all(checks.values())

if __name__=='__main__':main()
