"""Independently compare every fixed random route with global and CAE experts."""
from pathlib import Path
import collections,csv,json,statistics
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
import torch

BASE=Path(__file__).resolve().parent;S=BASE/'motor_random_20261208';OUT=S/'analysis';OUT.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(p,rr):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
pre=load(S/'audit/preflight.json');study=Path(pre['study']);packet=Path(pre['pack']);audit=load(S/'audit/execution.json')
assert audit['status']=='complete' and not audit['original_files_changed'] and not audit['input_source_changed']
manifest=read(packet/'manifest_1000.csv');test=[r for r in manifest if r['role']=='test'];val=[r for r in manifest if r['role']=='validation']
paths=[r['img_path'] for r in test];ys=np.array([int(r['image_anomaly']) for r in test]);assert len(test)==200 and ys.sum()==100
historical=read(study/'results/test_predictions.csv');metrics_old=read(packet/'test_metrics.csv')
models={};metrics_rows=[]
def calculate(labels,scores,threshold):
    pp=scores>threshold;pos=int(labels.sum());neg=len(labels)-pos;tp=int(((labels==1)&pp).sum());fp=int(((labels==0)&pp).sum());fn=pos-tp;tn=neg-fp
    return {'threshold':float(threshold),'n':len(labels),'normal':neg,'defects':pos,'fp':fp,'fn':fn,'tp':tp,'tn':tn,'recall':tp/pos,'fpr':fp/neg,'fnr':fn/pos,'precision':tp/(tp+fp),'balanced_accuracy':(tp/pos+tn/neg)/2,'f1':2*tp/(2*tp+fp+fn),'auroc':float(roc_auc_score(labels,scores)),'ap':float(average_precision_score(labels,scores))}
for name in ['global','CAE_KMeans_k2']:
    records={r['img_path']:r for r in historical if r['candidate']==name}
    assert set(records)==set(paths)
    for r in test:assert records[r['img_path']]['image_anomaly']==r['image_anomaly'] and records[r['img_path']]['object_name']==r['object_name']
    tt={float(r['threshold']) for r in records.values()};assert len(tt)==1;threshold=tt.pop()
    scores=np.array([float(records[p]['score']) for p in paths]);pp=np.array([int(records[p]['predicted']) for p in paths]);assert np.array_equal(pp,scores>threshold)
    result=calculate(ys,scores,threshold);old=next(r for r in metrics_old if r['candidate']==name)
    for k,v in result.items():
        if k in old:assert abs(v-float(old[k]))<1e-12,(name,k,v,old[k])
    models[name]={'scores':scores,'predicted':pp,'threshold':threshold,'group':[int(records[p]['cluster']) for p in paths]}
    metrics_rows.append({'model':name,'routing_seed':'historical',**result})
for seed in [17,29,43]:
    rr=read(S/f'results/{seed}/predictions.csv');by={r['img_path']:r for r in rr};assert len(rr)==400 and set(by)=={r['img_path'] for r in manifest if r['role'] in ['validation','test']}
    threshold=load(S/f'results/{seed}/threshold.json')['validation_threshold']
    scores=np.array([float(by[p]['score']) for p in paths]);pp=np.array([int(by[p]['predicted']) for p in paths]);assert np.array_equal(pp,scores>threshold)
    result=calculate(ys,scores,threshold);old=next(r for r in read(S/'results/summary.csv') if int(r['seed'])==seed)
    for k,v in result.items():
        if k in old:assert abs(v-float(old[k]))<1e-12,(seed,k)
    for row in rr:assert int(row['predicted'])==int(float(row['score'])>threshold)
    models[f'random_{seed}']={'scores':scores,'predicted':pp,'threshold':threshold,'group':[int(by[p]['group']) for p in paths]}
    metrics_rows.append({'model':f'random_{seed}','routing_seed':seed,**result})
paired=[];objects=[];changes=[];intervals=[]
for i,row in enumerate(test):
    result={k:row[k] for k in ['img_path','object_name','illumination','image_anomaly','detectable']}
    for name,model in models.items():
        result.update({f'{name}_score':float(model['scores'][i]),f'{name}_predicted':int(model['predicted'][i]),f'{name}_group':model['group'][i],f'{name}_threshold':model['threshold']})
    paired.append(result)
for obj in sorted({r['object_name'] for r in test}):
    ids=np.array([i for i,r in enumerate(test) if r['object_name']==obj]);assert len(ids)==10 and len(set(ys[ids]))==1
    item={'object_name':obj,'images':len(ids),'image_anomaly':int(ys[ids[0]])}
    for name,model in models.items():
        item[name+'_FP']=int(((ys[ids]==0)&(model['predicted'][ids]==1)).sum());item[name+'_FN']=int(((ys[ids]==1)&(model['predicted'][ids]==0)).sum())
    objects.append(item)
for baseline in ['global','CAE_KMeans_k2']:
    aa=models[baseline]['predicted']
    for seed in [17,29,43]:
        name=f'random_{seed}';bb=models[name]['predicted'];masks={'new_FP':(ys==0)&(aa==0)&(bb==1),'removed_FP':(ys==0)&(aa==1)&(bb==0),'new_FN':(ys==1)&(aa==1)&(bb==0),'recovered_FN':(ys==1)&(aa==0)&(bb==1)}
        for kind,mask in masks.items():
            rr=[test[i] for i in np.flatnonzero(mask)]
            changes.append({'baseline':baseline,'random_seed':seed,'change':kind,'images':len(rr),'objects':len({r['object_name'] for r in rr}),'object_names':'|'.join(sorted({r['object_name'] for r in rr})),'image_paths':'|'.join(r['img_path'] for r in rr)})
        # Descriptive paired bootstrap with objects as units, stratified by class.
        rng=np.random.default_rng(20261208);diffs={}
        for target,field in [(0,'FP'),(1,'FN')]:
            oo=[r for r in objects if r['image_anomaly']==target];assert len(oo)==10
            delta=np.array([r[name+'_'+field]-r[baseline+'_'+field] for r in oo]);boot=delta[rng.integers(0,10,size=(10000,10))].sum(axis=1)/100
            low,high=np.quantile(boot,[.025,.975]);diffs[field]={'difference':float(delta.sum()/100),'lower':float(low),'upper':float(high)}
            intervals.append({'baseline':baseline,'random_seed':seed,'metric':field+'_rate_random_minus_baseline','observed_difference':diffs[field]['difference'],'bootstrap_lower95':diffs[field]['lower'],'bootstrap_upper95':diffs[field]['upper'],'replicates':10000,'unit':'specimen,10 normal +10 defect, stratified paired resampling','qualification':'Descriptive conditional-on-model interval; does not include training or routing selection uncertainty.'})
random_rows=metrics_rows[2:]
ranges={k:{'mean':statistics.mean(r[k] for r in random_rows),'sample_sd':statistics.stdev(r[k] for r in random_rows),'min':min(r[k] for r in random_rows),'max':max(r[k] for r in random_rows)} for k in ['fp','fn','recall','fpr','balanced_accuracy','f1','auroc','ap']}
cae=metrics_rows[1]
comparisons=[{'seed':r['routing_seed'],'random_auroc_minus_CAE':r['auroc']-cae['auroc'],'random_BAC_minus_CAE':r['balanced_accuracy']-cae['balanced_accuracy'],'random_FP_minus_CAE':r['fp']-cae['fp'],'random_FN_minus_CAE':r['fn']-cae['fn']} for r in random_rows]
training=[]
for h in audit['heads']:
    ck=h['checkpoint_metadata'];training.append({'routing_seed':h['seed'],'expert_group':h['group'],'training_seed':42,'train_images':ck['train_images'],'validation_images':ck['validation_images'],'epochs':ck['epochs_run'],'optimizer_steps':h['optimizer_steps'],'layer4_weight_delta_l2':ck['layer4_weight_delta_l2'],'best_validation_auroc':ck['best_validation_auroc'],'initial_tensor_sha256':h['initial_tensor_sha256']})
illum=np.load(study/'results/routers/CAE_KMeans_k2_assignments.npy');roles={r:np.array([i for i,row in enumerate(manifest) if row['role']==r]) for r in ['train','validation','test']}
for group in [0,1]:
    ck=torch.load(study/f'results/classifiers/CAE_KMeans_k2/group{group}/head.pt',map_location='cpu',weights_only=True)
    assert ck['train_rows']==roles['train'][illum[roles['train']]==group].tolist() and ck['validation_rows']==roles['validation'][illum[roles['validation']]==group].tolist()
same_object_counts=collections.Counter(tuple(int(sum(illum[i]==g for i,r in enumerate(manifest) if r['object_name']==obj)) for g in [0,1]) for obj in {r['object_name'] for r in manifest})
assert same_object_counts=={(8,2):100}
result={'test_images':200,'test_objects':20,'normal':100,'defect':100,'historical_models_and_random_metrics':metrics_rows,'random_ranges':ranges,'comparisons':comparisons,'CAE_per_specimen_counts':'All100 specimens8:2, same as all3 fixed random plans','conclusion':'No stable advantage of illumination grouping over the supplied equal-capacity random routes in this development comparison. CAE lies within the random range; two random routes have higher AUROC/BAC. Global retains fewer total thresholded errors. Neither3 routes nor20 previously observed test specimens establish general causal or statistical superiority.','training':training,'bootstrap_scope':'Stratified paired specimen bootstrap10000, seed20261208, descriptive conditional on frozen models only, not independent training replicates or an external generalization confidence guarantee.','source_and_original_files_unchanged':True}
save(OUT/'results.json',result);write(OUT/'comparison_metrics.csv',metrics_rows);write(OUT/'random_ranges.csv',[{'metric':k,**v} for k,v in ranges.items()]);write(OUT/'paired_test_200.csv',paired);write(OUT/'by_object.csv',objects);write(OUT/'paired_changes.csv',changes);write(OUT/'paired_object_bootstrap.csv',intervals);write(OUT/'training_budget.csv',training)
print('MOTOR_RANDOM_ANALYSIS_COMPLETE',json.dumps({'metrics':metrics_rows,'ranges':ranges}),flush=True)
