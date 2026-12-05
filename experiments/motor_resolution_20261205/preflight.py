"""Freeze the received development protocol and verify it against the existing study."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 original=list(csv.DictReader((STUDY/'manifest_1000.csv').open(encoding='utf-8-sig',newline='')));lookup={r['img_path']:r for r in original}
 records=json.loads((BASE/'开发标注.json').read_text(encoding='utf-8'));assert len(records)==800 and len({r['img_path'] for r in records})==800
 assert Counter(r['role'] for r in records)=={'train':600,'validation':200},'Received development annotations must exclude original test rows'
 for r in records:
  old=lookup[r['img_path']]
  for key in ['role','object_name','image_anomaly','object_anomaly','illumination','view']:assert str(r[key])==str(old[key]),(r['img_path'],key)
 rows=[r for r in records if r['role']=='train'];assert len(rows)==600 and len({r['object_name'] for r in rows})==60
 assert Counter(int(r['image_anomaly']) for r in rows)=={0:300,1:300}
 provenance={r['path']:r['sha256'] for r in json.loads((STUDY/'data_provenance.json').read_text(encoding='utf-8'))['files']}
 for r in rows:assert sha(STUDY/'data'/r['img_path'])==provenance[r['img_path']]
 plans=[]
 for fold in [0,1,2]:
  held=np.array([i for i,r in enumerate(rows) if r['development_fold']==fold]);rest=[i for i,r in enumerate(rows) if r['development_fold']!=fold];rng=np.random.default_rng(42);inner=set()
  for label in ['0','1']:
   objects=sorted({rows[i]['object_name'] for i in rest if rows[i]['object_anomaly']==label});inner.update(rng.choice(objects,size=4,replace=False))
  train=np.array([i for i in rest if rows[i]['object_name'] not in inner]);validation=np.array([i for i in rest if rows[i]['object_name'] in inner]);roles={'train':train,'validation':validation,'held':held}
  objs={k:{rows[i]['object_name'] for i in ids} for k,ids in roles.items()};assert not(objs['train']&objs['validation'] or objs['train']&objs['held'] or objs['validation']&objs['held'])
  assert [len(roles[k]) for k in ['train','validation','held']]==[320,80,200]
  assert [len(objs[k]) for k in ['train','validation','held']]==[32,8,20]
  plans.append({'fold':fold,**{k+'_rows':ids.tolist() for k,ids in roles.items()},'objects':{k:sorted(v) for k,v in objs.items()},'class_counts':{k:dict(Counter(int(rows[i]['image_anomaly']) for i in ids)) for k,ids in roles.items()}})
 sources=[STUDY/'manifest_1000.csv',STUDY/'experiment.py',STUDY/'models.py',STUDY/'weights/resnet18-f37072fd.pth']+list((STUDY/'results/classifiers').rglob('head.pt'))+[STUDY/'results/validation_candidates.csv',STUDY/'results/test_metrics.csv']
 protocol={'study_root':str(STUDY),'received_runner_sha256':sha(BASE/'run_resolution.py'),'annotation_sha256':sha(BASE/'开发标注.json'),'source_artifact_sha256':{str(p.relative_to(STUDY)):sha(p) for p in sources},'resolutions':[224,448],'seed':42,'fold_plans':plans,'only_original_training_images_read':True,'original_validation_and_test_images_forbidden':True,'training':'exact imported original experiment.fit_head; layer4+FC only; ImageNet frozen prefix; max35epochs, lr2e-4, patience7, batch16; inner validation threshold','cache_scope':'600 original training images including outer held images, frozen prefix forward only; no statistics fit on held images','paired_analysis':'All600 unique outer-held predictions per size; same partitions; recovered/new missed defects and new/resolved false alarms; by illumination, defect type, and detectable flag','original_train_detectable_false_count':sum(r['detectable']=='False' for r in rows),'boxes':'Not used as model inputs or crop coordinates; image labels retained. Optional paired visual evidence only.','publication':'LOCAL ONLY; no Github writes','inferential_limits':'3 development folds, one seed per fold, previously exposed training objects, no new final test evaluation or posthoc threshold tuning'}
 frozen=BASE/'protocol_frozen.json'
 if frozen.exists():assert json.loads(frozen.read_text(encoding='utf-8'))==protocol,'Frozen protocol differs; use a new workspace instead of overwriting evidence'
 else:frozen.write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('PREFLIGHT_COMPLETE',[(p['fold'],p['class_counts']) for p in plans],flush=True)
if __name__=='__main__':main()
