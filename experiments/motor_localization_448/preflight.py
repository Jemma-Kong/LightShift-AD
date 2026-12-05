"""Verify supplied localization folds against actual previous classifier execution."""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,sys
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205';PREVIOUS=BASE.parent/'resolution_development_20261205'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
 return h.hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 source=json.loads((BASE/'received_source.json').read_text(encoding='utf-8'));original=read(STUDY/'manifest_1000.csv');lookup={r['img_path']:r for r in original if r['role']=='train'};provenance={r['path']:r['sha256'] for r in json.loads((STUDY/'data_provenance.json').read_text(encoding='utf-8'))['files']};previous=json.loads((PREVIOUS/'protocol_frozen.json').read_text(encoding='utf-8'));previous_rows=[r for r in json.loads((PREVIOUS/'开发标注.json').read_text(encoding='utf-8')) if r['role']=='train'];annotations={r['img_path']:r for r in previous_rows};plans=[]
 assert len(lookup)==600
 for path in lookup:assert sha(STUDY/'data'/path)==provenance[path]
 for fold in range(3):
  rows=json.loads((BASE/f'fold{fold}.json').read_text(encoding='utf-8'));assert len(rows)==600 and {r['img_path'] for r in rows}==set(lookup)
  oldplan=previous['fold_plans'][fold];sets={k:{r['img_path'] for r in rows if r['split']==k} for k in ['fit','val','held']}
  for name,old in [('fit','train'),('val','validation'),('held','held')]:assert sets[name]=={previous_rows[i]['img_path'] for i in oldplan[old+'_rows']}
  objects={name:{r['object_name'] for r in rows if r['split']==name} for name in sets};assert not(objects['fit']&objects['val'] or objects['fit']&objects['held'] or objects['val']&objects['held'])
  baseline={r['img_path']:float(r['score']) for name in ['validation','held'] for r in read(PREVIOUS/f'dev_448_fold{fold}'/(name+'_predictions.csv'))}
  for r in rows:
   old=lookup[r['img_path']]
   for field in ['object_name','image_anomaly','object_anomaly','illumination','role']:assert str(r[field])==str(old[field])
   assert r['boxes_xyxy']==annotations[r['img_path']]['boxes_xyxy'] and str(r['detectable'])==str(annotations[r['img_path']]['detectable'])
   assert r['role']=='train'
   if r['split'] in ['val','held']:assert float(r['baseline'])==baseline[r['img_path']]
   for box in r['boxes_xyxy']:assert len(box)==4 and 0<=box[0]<box[2]<=1024 and 0<=box[1]<box[3]<=1024
   if int(r['image_anomaly'])==0:assert not r['boxes_xyxy']
   elif str(r['detectable']).lower()!='false':assert r['boxes_xyxy']
  fit=[r for r in rows if r['split']=='fit' and str(r['detectable']).lower()!='false'];val=[r for r in rows if r['split']=='val'];held=[r for r in rows if r['split']=='held'];threshold=max(float(r['baseline']) for r in val if int(r['image_anomaly'])==0)
  plans.append({'fold':fold,'effective_fit_images':len(fit),'excluded_invisible_fit_images':320-len(fit),'fit_paths':[r['img_path'] for r in fit],'excluded_fit_paths':[r['img_path'] for r in rows if r['split']=='fit' and str(r['detectable']).lower()=='false'],'val_paths':[r['img_path'] for r in val],'held_paths':[r['img_path'] for r in held],'object_counts':{k:len(v) for k,v in objects.items()},'baseline_448_threshold_normal_validation_max':threshold,'baseline_448_held_fp':sum(float(r['baseline'])>threshold and int(r['image_anomaly'])==0 for r in held),'baseline_448_held_fn':sum(float(r['baseline'])<=threshold and int(r['image_anomaly'])==1 for r in held),'visible_hole_held_images':sum(r['object_name'].startswith('hole') and str(r['detectable']).lower()=='true' for r in held)})
 sourcefiles=[STUDY/'manifest_1000.csv',STUDY/'weights/resnet18-f37072fd.pth',STUDY/'experiment.py',STUDY/'models.py']+list(PREVIOUS.glob('dev_448_fold*/held_predictions.csv'))+list(PREVIOUS.glob('dev_448_fold*/validation_predictions.csv'))
 protocol={'source':source,'architecture':'torchvision ResNet18 ImageNet + newly initialized 128-channel FPN, FasterRCNN RPN and ROI head; anchors8/16/32/64/128','input_size':448,'seed':42,'epochs':12,'batch_size':2,'optimizer':'AdamW lr0.0002, default weight_decay0.01','fit_policy':'Only original train split, exclude detectable=False defect images; normal targets empty; early ResNet layers frozen, layer4/FPN/RPN/ROI trainable; BN statistics frozen; no augmentation','threshold_policy':'Per-model max normal score in inner validation, strict greater-than alarm; actual held FPR not guaranteed equal','localization_policy':'At least one above-threshold prediction with IoU>=0.5 to any original-coordinate ground-truth box. This is image-level any-box localization, not all-box coverage or AP.','baseline_source':'Exact recorded 448 classifier validation/held probabilities from preceding development study, rethresholded; not224 or CAE','fold_plans':plans,'source_artifact_sha256':{str(p.relative_to(BASE.parent)):sha(p) for p in sourcefiles},'publication':'Results local during execution; publication can be handled after completed review','limits':'Previously used original training objects; development evaluation, not new final test. Architectures, loss, budget, labels and invisible-image exclusion differ; whole-method comparison, not isolated causal effect of localization supervision.'}
 frozen=BASE/'protocol_frozen.json'
 if frozen.exists():assert json.loads(frozen.read_text(encoding='utf-8'))==protocol
 else:frozen.write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('LOCALIZATION_PREFLIGHT_COMPLETE',[(p['fold'],p['effective_fit_images'],p['baseline_448_held_fp'],p['baseline_448_held_fn']) for p in plans],flush=True)
if __name__=='__main__':main()
