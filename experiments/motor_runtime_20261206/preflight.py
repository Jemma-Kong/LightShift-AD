"""Freeze timing inputs/models and record CPU reconstruction deviations without calibration changes."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert (BASE/'crop_rebuild_timing.json').exists();receipt=load(BASE/'received_source.json');deviations=[];threshold_deltas=[];hashes={};configs=[]
 for filename,expected in receipt['files'].items():assert sha(BASE/filename)==expected
 for fold in range(3):
  initial=read(BASE/f'initial224_fold{fold}.csv');prior=read(ROOT/f'resolution_development_20261205/dev_224_fold{fold}/held_predictions.csv');assert initial==prior and len(initial)==200
  rows=load(BASE/f'fold{fold}.json');held=[r for r in rows if r['split']=='held'];assert [r['img_path'] for r in held]==[r['img_path'] for r in initial];assert all(r['role']=='train' for r in rows)
  old={r['img_path']:r for r in load(ROOT/f'localization_448_20261206/fold{fold}.json')};assert all(r['split']==old[r['img_path']]['split'] and r['boxes_xyxy']==old[r['img_path']]['boxes_xyxy'] for r in rows)
  rebuilt={r['path']:r for r in read(BASE/f'crop_rebuild_timed/held{fold}.csv')};ref={r['path']:r for r in read(BASE/f'reference_crop_fold{fold}.csv')};t=load(BASE/f'crop_rebuild_timed/thresholds{fold}.json');rt=load(BASE/f'reference_thresholds{fold}.json')
  val=read(BASE/f'crop_rebuild_timed/val{fold}.csv');assert t['low']==max(float(r['low']) for r in val if r['label']=='0')
  for path,r in rebuilt.items():deviations.append({'fold':fold,'path':path,'reference_low':float(ref[path]['low']),'cpu_rebuilt_low':float(r['low']),'delta':float(r['low'])-float(ref[path]['low']),'final_alarm_changed':r['low_alarm']!=ref[path]['low_alarm']})
  threshold_deltas.append({'fold':fold,'reference_low':rt['low'],'rebuilt_low':t['low'],'delta':t['low']-rt['low']})
  classifier=ROOT/f'resolution_development_20261205/dev_224_fold{fold}/baseline_resnet18_full.pt';detector=ROOT/f'localization_448_20261206/det_fold{fold}/detector.pt';head=BASE/f'crop_rebuild_timed/crop_head{fold}.npz';payload=torch.load(classifier,map_location='cpu',weights_only=True);assert payload['input_size']==224 and payload['frozen_trunk_fp16_boundary'];assert {float(r['threshold']) for r in initial}=={float(payload['threshold'])}
  config={'fold':fold,'paths':[r['img_path'] for r in held],'image_root':str(ROOT/'motor_unsup_20261205/data'),'classifier_checkpoint':str(classifier),'detector_checkpoint':str(detector),'detector_source':str(ROOT/'localization_448_20261206/detector_run.py'),'imagenet_weights':str(ROOT/'motor_unsup_20261205/weights/resnet18-f37072fd.pth'),'crop_head':str(head),'crop_threshold':t['low'],'reference_input_directory':str(BASE),'threshold_provenance':'Independent timed CPU reconstruction on fit only plus inner-validation normal max; frozen before GPU timing; no held calibration.'};save(BASE/f'configs/fold{fold}.json',config);configs.append(config)
  for p in [classifier,detector,head,BASE/f'crop_rebuild_timed/thresholds{fold}.json',BASE/f'configs/fold{fold}.json']:hashes[str(p.relative_to(ROOT))]=sha(p)
 for p in [ROOT/'motor_unsup_20261205/weights/resnet18-f37072fd.pth',ROOT/'localization_448_20261206/detector_run.py',BASE/'run_crops.py']:hashes[str(p.relative_to(ROOT))]=sha(p)
 for name,records in [('cpu_rebuild_score_deviations.csv',deviations),('cpu_rebuild_threshold_deviations.csv',threshold_deltas)]:
  with (BASE/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 protocol={'source':receipt,'paths':['A','B'],'repeats_each_path_each_fold':3,'job_order_each_fold':['A1','B1','B2','A2','A3','B3'],'fresh_process_per_job':True,'warmup':'One full200-image batch of the same path before one measured full batch per process','batch_size':1,'review_budget_per_B_batch':40,'route':'Released images only; average tie ranks of initial score ascending and negative central gray mean ascending;0.75score_rank+0.25darkness_rank descending,path ascending tie break','crop':'Real old448 detector first prediction, no GT; identical pair low geometry224->96 only; frozen ImageNet global pool512 features, CPU float64 sigmoid linear head','thresholds':'224 threshold from each full model; crop threshold from timed CPU rebuild inner validation only, frozen before GPU benchmark','cache':'OS cache not flushed, no decoded PNG/tensor cache; A opens200PNG, B opens200initial+40review PNG, within each review one decode shared by detector/low crop','timed_scope':'Wall clock from reading PNG through final alarm objects, CUDA synchronization; model/weight loading, warmup, head rebuild and output CSV serialization separately reported','latency_scope':'Batch-selected review requires waiting for full initial pass; per-image compute P95 is not online final response latency; sorting,queue wait,decision ready times reported','models_only_needed_by_path':True,'cpu_rebuild_max_low_score_difference':max(abs(r['delta']) for r in deviations),'cpu_rebuild_final_alarm_differences':sum(r['final_alarm_changed'] for r in deviations),'source_artifact_sha256':hashes,'publication':'Local GPU timing handoff, no automatic upload.','development_limit':'Previously inspected originaltrain specimens; score/decision reproduction and deployment timing only, not independent accuracy validation.'}
 target=BASE/'protocol_frozen.json'
 if target.exists():assert load(target)==protocol
 else:save(target,protocol)
 print('RUNTIME_PREFLIGHT_COMPLETE','CPU_HEAD_MAX_DIFF',protocol['cpu_rebuild_max_low_score_difference'],'CPU_ALARM_DIFF',protocol['cpu_rebuild_final_alarm_differences'],flush=True)
if __name__=='__main__':main()
