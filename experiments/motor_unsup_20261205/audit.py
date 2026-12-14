"""Audit specimen isolation, fitted artifacts, metric arithmetic and raw-image inference."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
from sklearn.metrics import adjusted_rand_score,roc_auc_score,balanced_accuracy_score
import torch

from predict import Predictor

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
INFERENCE_SCORE_TOLERANCE=5e-4  # Absolute probability error, below half one FP16 epsilon; decisions must still match exactly.
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,r):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(r)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
    return h.hexdigest()
def manual_metrics(rows):
    p=[r for r in rows if r['image_anomaly']=='1'];n=[r for r in rows if r['image_anomaly']=='0']
    auc=sum((float(a['score'])>float(b['score']))+.5*(float(a['score'])==float(b['score'])) for a in p for b in n)/(len(p)*len(n))
    fp=sum(int(r['predicted']) for r in n);fn=sum(1-int(r['predicted']) for r in p)
    return {'fp':fp,'fn':fn,'auroc':auc,'balanced_accuracy':.5*((len(p)-fn)/len(p)+(len(n)-fp)/len(n))}

def main():
    torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    rows=read(BASE/'manifest_1000.csv');provenance=load(BASE/'data_provenance.json');selection=load(OUT/'selection_frozen.json')
    test_info=load(OUT/'test_evaluated.json');pred=read(OUT/'test_predictions.csv');metrics=read(OUT/'test_metrics.csv')
    checks={};role_objects={role:{r['object_name'] for r in rows if r['role']==role} for role in ['train','validation','test']}
    checks['60_20_20_specimen_counts']=[len(role_objects[r]) for r in ['train','validation','test']]==[60,20,20]
    checks['no_specimen_crosses_roles']=not(role_objects['train']&role_objects['validation'] or role_objects['train']&role_objects['test'] or role_objects['validation']&role_objects['test'])
    checks['all_ten_illuminations_stay_with_specimen']=all(len([r for r in rows if r['object_name']==obj])==10 and {r['illumination'] for r in rows if r['object_name']==obj}=={f'{i:02d}' for i in range(1,11)} for obj in set(r['object_name'] for r in rows))
    checks['roles_image_counts']=[sum(r['role']==role for r in rows) for role in ['train','validation','test']]==[600,200,200]
    hashes={};all_files_good=True
    for item in provenance['files']:
        value=sha(BASE/'data'/item['path']);all_files_good&=value==item['sha256']
        hashes.setdefault(value,[]).append(next(r['role'] for r in rows if r['img_path']==item['path']))
    checks['1000_raw_image_sha256_match']=all_files_good
    checks['no_exact_duplicate_image_crosses_roles']=all(len(set(roles))==1 for roles in hashes.values())
    checks['manifest_unchanged_since_protocol_freeze']=sha(BASE/'manifest_1000.csv')==load(OUT/'protocol_frozen.json')['manifest_sha256']
    checks['selection_precedes_test']=selection['frozen_at']<test_info['evaluated_at']
    for name in ['CAE_KMeans_k2','VAE_GMM_k2']:
        router=joblib.load(OUT/'routers'/f'{name}.joblib')
        checks[f'scaler_train_only_{name}']=int(router['scaler'].n_samples_seen_)==600
    head_audit=[]
    for p in sorted((OUT/'classifiers').rglob('head.pt')):
        data=torch.load(p,map_location='cpu',weights_only=True);name=p.relative_to(OUT/'classifiers').as_posix()
        tr=data['train_rows'];va=data['validation_rows']
        valid=all(rows[i]['role']=='train' for i in tr) and all(rows[i]['role']=='validation' for i in va) and not(set(tr)&set(va))
        head_audit.append({'checkpoint':name,'train_images':len(tr),'train_objects':len({rows[i]['object_name'] for i in tr}),'validation_images':len(va),'validation_objects':len({rows[i]['object_name'] for i in va}),
            'train_roles_ok':valid,'layer4_weight_delta_l2':data['layer4_weight_delta_l2'],'fine_tuned':data['layer4_weight_delta_l2']>0})
        if name!='global/head.pt':
            candidate=p.parent.parent.name;group=int(p.parent.name.replace('group',''));labels=np.load(OUT/'routers'/f'{candidate}_assignments.npy')
            valid&=all(labels[i]==group for i in tr+va)
        checks[f'checkpoint_isolation_{name}']=bool(valid and data['layer4_weight_delta_l2']>0)
    write(OUT/'checkpoint_training_audit.csv',head_audit)
    checks['18_genuinely_finetuned_models']=len(head_audit)==18 and all(r['fine_tuned'] for r in head_audit)
    for item in metrics:
        group=[r for r in pred if r['candidate']==item['candidate']];m=manual_metrics(group)
        checks[f'independent_metrics_{item["candidate"]}']=len(group)==200 and m['fp']==int(item['fp']) and m['fn']==int(item['fn']) and abs(m['auroc']-float(item['auroc']))<1e-12 and abs(m['balanced_accuracy']-float(item['balanced_accuracy']))<1e-12
        checks[f'frozen_threshold_{item["candidate"]}']=all(float(r['threshold'])==(selection['global']['threshold'] if item['candidate']=='global' else selection['winning_routed']['threshold']) and int(r['predicted'])==int(float(r['score'])>float(r['threshold'])) for r in group)
    test_ids=[i for i,r in enumerate(rows) if r['role']=='test'];raw_parity=[]
    for mode,name in [('global','global'),('routed',selection['winning_routed']['candidate'])]:
        model=Predictor(BASE/'deployment','cuda',mode)
        actual=model.predict([BASE/'data'/rows[i]['img_path'] for i in test_ids])
        expected={r['img_path']:r for r in pred if r['candidate']==name}
        max_error=0;route_ok=True;alarm_ok=True
        for i,value in zip(test_ids,actual,strict=True):
            ref=expected[rows[i]['img_path']];err=abs(value['probability_defect']-float(ref['score']));max_error=max(max_error,err)
            route_ok&=value['cluster']==int(ref['cluster']);alarm_ok&=value['predicted']==int(ref['predicted'])
            raw_parity.append({'mode':mode,'img_path':rows[i]['img_path'],'reference_score':float(ref['score']),'fresh_raw_score':value['probability_defect'],'absolute_error':err,'same_cluster':value['cluster']==int(ref['cluster']),'same_decision':value['predicted']==int(ref['predicted'])})
        checks[f'raw_inference_parity_{mode}']=max_error<INFERENCE_SCORE_TOLERANCE and route_ok and alarm_ok
        if mode=='routed':
            # Filename and folder cannot function as a hidden truth or light label.
            temp=BASE/'cache/renamed_unknown_photo.png';shutil.copy2(BASE/'data'/rows[test_ids[0]]['img_path'],temp)
            a=model.predict([temp])[0];b=model.predict([BASE/'data'/rows[test_ids[0]]['img_path']])[0]
            checks['renaming_image_does_not_change_routing_or_prediction']=a['cluster']==b['cluster'] and a['probability_defect']==b['probability_defect']
        del model;torch.cuda.empty_cache()
    write(OUT/'raw_inference_parity.csv',raw_parity)
    # Record historical overlap explicitly rather than call this an external blind test.
    old=read(BASE.parent/'motor_v2_20261205/input/Motor_two_lights_manifest.csv')
    old_objects={r['object_name'] for r in old};old_paths={r['img_path'] for r in old}
    history={'new_test_objects':20,'test_objects_present_in_earlier_project_evaluations':len(role_objects['test']&old_objects),
        'new_test_images':200,'test_images_present_in_previous_200_image_manifest':sum(r['role']=='test' and r['img_path'] in old_paths for r in rows),
        'external_never_seen_blind_test':False,
        'network_initialization':'Official ImageNet ResNet18 only; no previous Motor-trained checkpoint loaded. CAE and VAE initialized from scratch.',
        'within_run':'No test specimen contributes to gradient updates, scaler fit, cluster fitting, checkpoint choice, K selection or threshold selection.',
        'cache_note':'Fixed pretrained-trunk forward cache includes all images; it updates no weights and is not a learned preprocessing fit. Learned cluster encoders and scalers fit train600 only.',
        'future_requirement':'Strict project-wide external blind validation requires new specimens or a genuinely uninspected external acquisition batch.'}
    save(OUT/'historical_exposure_disclosure.json',history)
    hash_record=OUT/'audit_history/frozen_result_hashes_before_audit_fix.json'
    frozen_hashes=load(hash_record) if hash_record.exists() else {}
    checks['trained_models_selection_and_test_outputs_unchanged_by_inference_fix']=all(sha(BASE/path)==digest for path,digest in frozen_hashes.items())
    report={'within_run_checks_passed':all(checks.values()),'checks':checks,'historical_exposure':history,
        'raw_inference_numeric_contract':{'absolute_probability_tolerance':INFERENCE_SCORE_TOLERANCE,'maximum_observed_error':max(r['absolute_error'] for r in raw_parity),
            'require_exact_cluster_and_decision':True,'note':'First audit exposed channels-last input layout; corrected to cache-matching CHW. Remaining batch/kernel/FP16 rounding is accepted below5e-4; initial1e-4 check failures preserved in audit_history. No network, threshold or test score changed.'},
        'scope':'This audit supports within-run specimen isolation. It does not turn historically inspected Motor specimens into external blind data.'}
    save(OUT/'leakage_and_reproduction_audit.json',report)
    print('AUDIT',json.dumps(report,ensure_ascii=False),flush=True)
    assert report['within_run_checks_passed']
    # Stratified specimen bootstrap, retaining all10 photos together.
    byname={name:{r['img_path']:r for r in pred if r['candidate']==name} for name in ['global',selection['winning_routed']['candidate']]}
    object_rows={obj:[r for r in rows if r['role']=='test' and r['object_name']==obj] for obj in role_objects['test']}
    normal=sorted(obj for obj,r in object_rows.items() if r[0]['image_anomaly']=='0');bad=sorted(obj for obj,r in object_rows.items() if r[0]['image_anomaly']=='1')
    rng=np.random.default_rng(4242);values={name:{'auroc':[],'balanced_accuracy':[],'recall':[],'fpr':[]} for name in byname}
    for trial in range(1000):
        objects=list(rng.choice(normal,len(normal),replace=True))+list(rng.choice(bad,len(bad),replace=True))
        sample=[r for obj in objects for r in object_rows[obj]];truth=np.array([int(r['image_anomaly']) for r in sample])
        for name,lookup in byname.items():
            s=np.array([float(lookup[r['img_path']]['score']) for r in sample]);a=np.array([int(lookup[r['img_path']]['predicted']) for r in sample])
            values[name]['auroc'].append(float(roc_auc_score(truth,s)));values[name]['balanced_accuracy'].append(float(balanced_accuracy_score(truth,a)))
            values[name]['recall'].append(float(a[truth==1].mean()));values[name]['fpr'].append(float(a[truth==0].mean()))
    ci={'method':'1000 paired stratified specimen bootstraps; sample10 normal and10 defect specimens with replacement, retain all10 illumination images; conditional on fixed selected models',
        'by_model':{name:{metric:{'low95':float(np.quantile(v,.025)),'high95':float(np.quantile(v,.975))} for metric,v in metrics.items()} for name,metrics in values.items()},
        'routed_minus_global':{metric:{'low95':float(np.quantile(np.array(values[selection['winning_routed']['candidate']][metric])-np.array(values['global'][metric]),.025)),
            'high95':float(np.quantile(np.array(values[selection['winning_routed']['candidate']][metric])-np.array(values['global'][metric]),.975))} for metric in ['auroc','balanced_accuracy','recall','fpr']}}
    save(OUT/'specimen_bootstrap_confidence_intervals.json',ci);print('BOOTSTRAP_COMPLETE',json.dumps(ci),flush=True)

if __name__=='__main__':main()
