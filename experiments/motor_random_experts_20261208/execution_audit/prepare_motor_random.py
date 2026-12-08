"""Verify the fixed equal-capacity random-expert task and historical assets."""
from pathlib import Path
import collections,csv,hashlib,json,shutil,zipfile
import numpy as np
import torch

BASE=Path(__file__).resolve().parent;S=BASE/'motor_random_20261208';S.mkdir(exist_ok=False)
(S/'audit').mkdir();(S/'logs').mkdir()
source=next((BASE/'github_handoff/LightShift-AD-motor-random-input/reports/member4_report_kit/dec08/motor_experts').glob('*.zip'))
digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest=='2efd877d86df1ee88f40d4639b8fa61c82680ddda0db3382e46f3c0aa20a0715'
shutil.copy2(source,S/'source_packet.zip')
with zipfile.ZipFile(source) as z:
    assert z.testzip() is None
    for name in z.namelist():assert (S/'input'/name).resolve().is_relative_to((S/'input').resolve())
    z.extractall(S/'input')
pack=next((S/'input').iterdir());study=BASE/'motor_unsup_20261205'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=read(pack/'manifest_1000.csv');assert rows==read(study/'manifest_1000.csv') and len(rows)==1000
roles={s:[i for i,r in enumerate(rows) if r['role']==s] for s in ['train','validation','test']}
objects={s:{rows[i]['object_name'] for i in ids} for s,ids in roles.items()}
assert [len(v) for v in objects.values()]==[60,20,20]
assert [len(v) for v in roles.values()]==[600,200,200]
assert not any(objects[a]&objects[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
assert all(sum(r['object_name']==obj for r in rows)==10 for obj in set.union(*objects.values()))
environment=json.loads((pack/'environment_and_cache.json').read_text(encoding='utf-8'))
cache=study/'cache/trunk_original_flip.npy';assert sha(cache)==environment['cache']['trunk_sha256']
features=np.load(cache,mmap_mode='r');assert features.shape==(2,1000,256,14,14) and features.dtype==np.float16
head=torch.load(study/'results/classifiers/global/head.pt',map_location='cpu',weights_only=True)
assert head['train_rows']==roles['train'] and head['validation_rows']==roles['validation']
routes=read(pack/'routes.csv');assert len(routes)==3000
assert {int(r['seed']) for r in routes}=={17,29,43}
by_path={r['img_path']:r for r in rows};details={};illum=np.load(study/'results/routers/CAE_KMeans_k2_assignments.npy')
assert illum.shape==(1000,) and set(illum.tolist())=={0,1}
illum_stats={s:{str(g):{'images':int(sum(illum[i]==g for i in ids)),'labels':dict(collections.Counter(rows[i]['image_anomaly'] for i in ids if illum[i]==g))} for g in [0,1]} for s,ids in roles.items()}
for seed in [17,29,43]:
    rr=[r for r in routes if int(r['seed'])==seed];mapping={r['img_path']:int(r['group']) for r in rr}
    assert len(mapping)==1000 and set(mapping)==set(by_path) and set(mapping.values())=={0,1}
    for r in rr:assert r['role']==by_path[r['img_path']]['role']
    for obj in set.union(*objects.values()):assert collections.Counter(mapping[r['img_path']] for r in rows if r['object_name']==obj)=={0:8,1:2}
    labels=np.array([mapping[r['img_path']] for r in rows])
    details[seed]={s:{str(g):{'images':int(sum(labels[i]==g for i in ids)),'labels':dict(collections.Counter(rows[i]['image_anomaly'] for i in ids if labels[i]==g))} for g in [0,1]} for s,ids in roles.items()}
    assert details[seed]==illum_stats,(details[seed],illum_stats)
same={name:pack.joinpath(name).read_text(encoding='utf-8-sig')==study.joinpath(name).read_text(encoding='utf-8-sig') for name in ['experiment.py','models.py']}
assert all(same.values()),same
assert read(pack/'test_metrics.csv')==read(study/'results/test_metrics.csv')
weight=study/'weights/resnet18-f37072fd.pth';assert sha(weight)=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
paths=['manifest_1000.csv','experiment.py','models.py','protocol.json','data_provenance.json','cache/trunk_original_flip.npy','weights/resnet18-f37072fd.pth']
paths+=[str(p.relative_to(study)).replace('\\','/') for folder in ['results','baseline_audit','deployment','patchcore_comparison'] for p in (study/folder).rglob('*') if p.is_file() and p.suffix!='.pyc']
frozen={name:sha(study/name) for name in paths}
source_hashes={str(p.relative_to(pack)).replace('\\','/'):sha(p) for p in pack.rglob('*') if p.is_file()}
data={'source_commit':'f3011c56ebef8f6b9b65326c9956226ad2d317d3','source_zip_sha256':digest,'zip_crc':'passed','pack':str(pack),'study':str(study),'roles':{s:{'images':len(roles[s]),'objects':len(objects[s]),'labels':dict(collections.Counter(rows[i]['image_anomaly'] for i in roles[s]))} for s in roles},'illumination_group_counts':illum_stats,'random_group_counts':details,'same_normalized_source':same,'cache_shape':list(features.shape),'cache_dtype':str(features.dtype),'cache_sha256':environment['cache']['trunk_sha256'],'global_checkpoint_metadata':{k:v for k,v in head.items() if k!='state_dict'},'input_source_hashes':source_hashes,'frozen_original_files':frozen}
(S/'audit/preflight.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
protocol={'date':'2026-12-08','question':'Does learned illumination grouping outperform arbitrary grouping with matched capacity on the fixed Motor development split?','source':'f3011c5, source ZIP2efd877d...a0715; incoming run_control.py retained unchanged.','split':'Original60/20/20 specimens,600/200/200 images. Same specimen remains within one role, but its10 illumination photos split8:2 across experts as the supplied mechanism control.','assets':'Reuse exact original fixed ImageNet feature cache and global supervised head. Do not substitute Ring models or recompute/retune historical baseline.','routes':'Use supplied seed17,29,43 routes.csv exactly, fixed before this run. These are routing identifiers; each fit_head uses original training RNG42. Three routing plans are not3 independent test datasets.','matching':'Per role/group image and target counts exactly equal existing CAE_KMeans_k2; verify per-specimen8:2. Random routes are filename/object-batch mechanism controls, not a learned single-image deployment router. Route-generation source was not provided; report them as supplied fixed plans.','training':'From original global layer4+FC for every expert. fit_head15epoch max/lr0.0001/patience5, seed42, AdamW weight_decay0.0001, batch16, original flip augmentation. Same early-stop rule permits different actual epoch/step counts.','selection':'Per-expert early stopping uses its validation group only. One threshold per routing seed from combined200 validation scores, strict>. Freeze both trained models/threshold before test inference for that seed. Report all3 seeds and ranges, not only the best.','audit':'Guard feature access for train/validation/test roles and groups; prohibit test-feature/label use in fitting or threshold selection. Original fixed cache includes held images in eval/no-grad feature extraction; no adaptation on them. All study files read-only, new outputs separate.','interpretation':'Compare with fixed global andCAE historical200-image test outputs; specimen-paired FP/FN changes and grouping effects. Test photos/history already viewed, so development evidence, not new blind validation or universal illumination causality. Official ImageNet initialization declared, absolute pretraining overlap not proven.','handoff':'Follow existing handoff workflow for only this new random-expert experiment. Preserve all original/historical outputs; earlier private external/ablation studies excluded from publication.'}
(S/'protocol_frozen.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
print('MOTOR_RANDOM_PREFLIGHT_PASSED',json.dumps({'role_counts':data['roles'],'illumination_counts':illum_stats,'seeds':[17,29,43],'historical_files_frozen':len(frozen)}),flush=True)
