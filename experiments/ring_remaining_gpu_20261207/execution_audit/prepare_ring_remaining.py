"""Freeze and validate the two-fold task; reuse immutable original input bytes."""
from pathlib import Path
import collections,csv,hashlib,json,subprocess,sys,zipfile

ROOT=Path(__file__).resolve().parent;S=ROOT/'ring_remaining_20261207'
S.mkdir(exist_ok=False);(S/'audit').mkdir();(S/'logs').mkdir()
source=ROOT/'github_handoff/LightShift-AD-ring-remaining-input/handoff/member1_gpu/ring_folds1_2_gpu.zip'
raw=source.read_bytes();digest=hashlib.sha256(raw).hexdigest()
assert digest=='be433c5a7b57cc75a516ae8de29b5652e259a945282e7eee7dc51c7e3b1709cf'
(S/'ring_folds1_2_gpu.zip').write_bytes(raw)
run=S/'run';run.mkdir()
with zipfile.ZipFile(source) as z:
    assert z.testzip() is None
    for n in z.namelist():assert (run/n).resolve().is_relative_to(run.resolve())
    z.extractall(run)
base=ROOT/'ring_fold0_20261206/input'
hashes=json.loads((base/'checksums.json').read_text(encoding='utf-8'))
bad=[]
for i,(name,expected) in enumerate(hashes.items()):
    actual=hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()
    if actual!=expected:bad.append(name)
    if i%150==0:print('INPUT_HASHES',i,'/',len(hashes),flush=True)
assert not bad,bad
old=list(csv.DictReader((base/'Ring_fold0.csv').open(encoding='utf-8-sig')))
old_by={r['img_path']:r for r in old};heldsets={0:{r['object_name'] for r in old if r['split']=='held'}}
details={};sources={}
for fold in (1,2):
    d=run/f'fold{fold}'
    rr=list(csv.DictReader((d/f'Ring_fold{fold}.csv').open(encoding='utf-8-sig')))
    assert len(rr)==600 and {r['img_path'] for r in rr}==set(old_by)
    for row in rr:
        for k in ['img_path','object_name','image_anomaly','object_anomaly','illumination','view','mask_path','detectable']:
            assert row[k]==old_by[row['img_path']][k],(fold,row['img_path'],k)
    groups={s:{r['object_name'] for r in rr if r['split']==s} for s in ['fit','val','held']}
    assert [len(groups[s]) for s in groups]==[32,8,20]
    assert not any(groups[a]&groups[b] for a,b in [('fit','val'),('fit','held'),('val','held')])
    assert [sum(r['split']==s for r in rr) for s in groups]==[320,80,200]
    assert all(len([r for r in rr if r['object_name']==obj])==10 for obj in set.union(*groups.values()))
    heldsets[fold]=groups['held']
    details[fold]={s:{'images':sum(r['split']==s for r in rr),'objects':len(groups[s]),'labels':dict(collections.Counter(r['image_anomaly'] for r in rr if r['split']==s))} for s in groups}
    details[fold]['effective_detector_fit']=sum(r['split']=='fit' and r['detectable'].lower()!='false' for r in rr)
    for p in d.glob('*.py'):
        compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
        sources[str(p.relative_to(run))]=hashlib.sha256(p.read_bytes()).hexdigest()
assert not any(heldsets[a]&heldsets[b] for a,b in [(0,1),(0,2),(1,2)])
assert len(set.union(*heldsets.values()))==60
before={str(p.relative_to(base)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in base.rglob('*') if p.is_file() and p.suffix!='.pyc' and not any(v in p.parts for v in ['fold0_local','fold0_timing'])}
result={'source_commit':'bb3eb14299f669c78c10f887e9abbde76c54c1b8','source_zip_bytes':len(raw),'source_zip_sha256':digest,'zip_crc':'passed','base':str(base),'run':str(run),'original_manifest_hashes_verified':len(hashes),'original_mismatches':bad,'folds':details,'three_held_sets_disjoint_and_cover60_objects':True,'all_folds_total_image_labels':dict(collections.Counter(r['image_anomaly'] for r in old)),'source_hashes':sources,'original_files_frozen':before}
(S/'audit/preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
protocol={'date':'2026-12-07','scope':'Complete Ring folds1/2 using source bb3eb14; retain historical fold0 exactly. Publish results and handoff after execution; prepare a message for Jemma.','selection':'No new seeds/model/threshold/routing/budget changes. Original full images; no dark-image enhancement.','training':'Per fold independent pretrained ResNet18 initial head, 35epoch max/lr0.0002/patience7/seed42; locator448 12epochs/AdamW0.0002/batch2/seed42, BN eval; crop head fixedImageNet96px/LogisticRegression C1 on fit two-scale crops.','calibration':'Initial head weight selection/threshold on its val only. Crop threshold max val-normal score, strict>. Held never influences model/threshold choices.','routing':'40 of200 batch inputs selected only among initial releases, 0.75 score rank +0.25 central darkness rank; first detector box and low crop; OR initial alarms.','timing':'Unchanged time_ring.py, A/B each3 fresh workers AB/BA/AB, batch1, warm200 then measured200, PNG decode actual, no reference/GT driving worker. GPU scores/routing drift retained separately from offline tables.','audit':'Initial feature extraction is fixed eval/no-grad on all images; head feature access guarded to fit or val only. Original code executed via observational wrappers; local fit/mask/calibration/held guards. Strict no data writes for hardlinked original data/weights.','interpretation':'Answer selection coverage, conditional recovery by image/specimen and new FP, computation cost, and actual GPU drift per fold. Historical fold0 initial was CPU; new initial trained GPU. All600 images have previous project exposure; cross-validation development not a fresh external blind test. Only three fold-held results pooled once (600 total, normal310/defect290); timing repetitions not independent samples.','original_source_bytes':'Kept including CRCRLF line endings; no normalization of executed source.','publication':'Explicit user authorization to publish these results to GitHub; private earlier studies excluded.'}
(S/'protocol_frozen.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
print('REMAINING_PREFLIGHT_PASSED',json.dumps(details),flush=True)
