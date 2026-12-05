"""Freeze the paired RoI comparison against the actual prior localization run."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent;PREV=BASE.parent/'localization_448_20261206';STUDY=BASE.parent/'motor_unsup_20261205'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 previous=load(PREV/'protocol_frozen.json');audits=load(PREV/'analysis/final_audit.json');plans=[];hashes={}
 assert sha(BASE/'detector_run.py')==sha(PREV/'detector_run.py')
 for fold in range(3):
  rows=load(BASE/f'fold{fold}.json');assert rows==load(PREV/f'fold{fold}.json');assert len(rows)==600 and all(r['role']=='train' for r in rows)
  plan=previous['fold_plans'][fold];checkpoint=PREV/f'det_fold{fold}/detector.pt';assert sha(checkpoint)==audits['checkpoint_sha256'][f'det_fold{fold}/detector.pt']
  fit=[r for r in rows if r['split']=='fit' and str(r['detectable']).lower()!='false'];normal=[r for r in fit if int(r['image_anomaly'])==0];positive=[r for r in fit if int(r['image_anomaly'])==1];assert len(normal)==160 and all(r['boxes_xyxy'] for r in positive)
  plans.append({'fold':fold,'effective_fit_images':len(fit),'fit_paths':[r['img_path'] for r in fit],'normal_fit_paths':[r['img_path'] for r in normal],'positive_fit_paths':[r['img_path'] for r in positive],'normal_roi_count':len(normal),'positive_roi_count':sum(len(r['boxes_xyxy']) for r in positive),'val_paths':plan['val_paths'],'held_paths':plan['held_paths'],'checkpoint_sha256':sha(checkpoint),'excluded_fit_paths':plan['excluded_fit_paths']})
  for path in [checkpoint,PREV/f'det_fold{fold}/val.json',PREV/f'det_fold{fold}/held.json',PREV/f'det_fold{fold}/thresholds.json',BASE/f'fold{fold}.json']:hashes[str(path.relative_to(BASE.parent))]=sha(path)
 for path in [BASE/'compare_roi.py',BASE/'detector_run.py',STUDY/'manifest_1000.csv']:hashes[str(path.relative_to(BASE.parent))]=sha(path)
 protocol={'received_archive':load(BASE/'received_archive.json'),'source_sha256':sha(BASE/'compare_roi.py'),'detector_source_sha256':sha(BASE/'detector_run.py'),'folds':plans,'initial_checkpoint_policy':'Each arm starts from same prior per-fold detector, heads reset between arms; no cross-arm optimizer state.','trainable':'Only roi_heads.box_predictor.cls_score weight+bias; cached fit RoI vectors; backbone,FPN,RPN,box_head,box_regressor and BN statistics unchanged.','sampling':'One highest old-classifier-probability RPN RoI vs one uniform random RPN RoI per same fit normal image, same proposal pool; overlap permitted; identical visible-defect GT box vectors.','budget':'Original tune:3epochs, AdamW lr1e-4 default weight_decay0.01,batch32, torch.Generator seed42 identical batches; Python random.Random42 for mining control.','reproduction_gate':'Re-evaluate original validation and held scores, geometry, threshold and alarms; require exact per-path score and decisions before tuning either arm.','threshold':'Per-arm max inner-validation normal score, strict score>threshold. No held threshold tuning or matched-FPR search.','source_artifact_sha256':hashes,'interpretation':'Development study on previously inspected held specimens; actual held FPR may differ under same calibration rule. Image alarm differs from localized above-threshold box IoU>=0.5;39 visible hole photos from4 objects.','publication':'Local execution and handoff; no automatic new GitHub publication in this runner.'}
 path=BASE/'protocol_frozen.json'
 if path.exists():assert load(path)==protocol
 else:path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('HARD_NEGATIVE_PREFLIGHT_COMPLETE',[(r['fold'],r['normal_roi_count'],r['positive_roi_count']) for r in plans],flush=True)
if __name__=='__main__':main()
