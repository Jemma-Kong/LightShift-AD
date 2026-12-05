"""Audit-only execution wrapper for the received paired RoI source."""
import argparse,csv,hashlib,json,math,sys,traceback
from pathlib import Path
from datetime import datetime,timezone
import torch
from torch.nn.functional import cross_entropy
from PIL import Image
import compare_roi as supplied
from preflight import sha,load,BASE
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest_tensor(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def state_hash(model,head=False):
 h=hashlib.sha256()
 for key,value in model.state_dict().items():
  if key.startswith('roi_heads.box_predictor.cls_score.')!=head:continue
  h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--study-root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--device',default='cuda');args=p.parse_args();args.study_root=args.study_root.resolve();args.previous=args.previous.resolve();args.out=args.out.resolve();out=args.out
 assert torch.cuda.is_available();torch.set_num_threads(6);protocol=load(BASE/'protocol_frozen.json');plan=protocol['folds'][args.fold];assert sha(BASE/'compare_roi.py')==protocol['source_sha256'];assert sha(args.previous/f'det_fold{args.fold}/detector.pt')==plan['checkpoint_sha256']
 original_sample=supplied.sample;original_features=supplied.training_features;original_evaluate=supplied.evaluate;original_tune=supplied.tune;original_open=Image.open;stage='mining';calls=0;tune_calls=0;model_ref={};counts={'mining':0,'validation':0,'held':0};current_row={};allpaths=set(plan['fit_paths']+plan['val_paths']+plan['held_paths']);allowed_images={str((args.study_root/'data'/v).resolve()) for v in allpaths};original_verified=False;original_threshold=None;nonhead_hash=None;initial_head_hash=None;positive_hash=None;label_hash=None;fit_plans=[];mining_log=[]
 def guarded_open(fp,*a,**kw):
  if isinstance(fp,(str,Path)) and Path(fp).resolve().is_relative_to((args.study_root/'data').resolve()):assert str(Path(fp).resolve()) in allowed_images,'Original validation/test or excluded fit image read'
  return original_open(fp,*a,**kw)
 def guarded_sample(row,root,device):
  allowed=plan['fit_paths'] if stage=='mining' else plan['val_paths'] if stage=='validation' else plan['held_paths'];assert row['img_path'] in allowed
  if stage=='mining':assert str(row['detectable']).lower()!='false'
  counts[stage]+=1;current_row.clear();current_row.update(row);return original_sample(row,root,device)
 def mined_features(model,image,target,rng):
  nonlocal nonhead_hash,initial_head_hash
  assert stage=='mining' and not model.training;model_ref['model']=model
  if nonhead_hash is None:nonhead_hash=state_hash(model);initial_head_hash=state_hash(model,True)
  result=original_features(model,image,target,rng)
  if result is not None:
   vectors,selection=result;assert not vectors.requires_grad
   if selection is not None:mining_log.append({'img_path':current_row['img_path'],'hard_score':selection['scores'][0],'random_score':selection['scores'][1],'same_box':selection['boxes_448'][0]==selection['boxes_448'][1],'hard_vector_sha256':digest_tensor(vectors[0]),'random_vector_sha256':digest_tensor(vectors[1])})
  if counts['mining']%80==0:print('MINING_PROGRESS',args.fold,counts['mining'],plan['effective_fit_images'],flush=True)
  return result
 def audited_evaluate(model,rows,root,device):
  nonlocal stage,calls,original_verified,original_threshold
  arm=['original','random','hard'][calls//2];stage='validation' if calls%2==0 else 'held';assert {r['img_path'] for r in rows}==set(plan['val_paths' if stage=='validation' else 'held_paths']);assert state_hash(model)==nonhead_hash
  if arm!='original':assert original_verified
  if stage=='held':
   threshold=load(out/f'{arm}_validation.json')['threshold'];save(out/f'{arm}_threshold_frozen.json',{'frozen_before_held_utc':datetime.now(timezone.utc).isoformat(),'threshold':threshold,'source':'max inner-validation normal score; strict greater-than','held_not_used':True})
  results=original_evaluate(model,rows,root,device)
  if arm=='original':
   old={r['path']:r for r in load(args.previous/f'det_fold{args.fold}'/('val.json' if stage=='validation' else 'held.json'))};diff=[]
   for r in results:
    expected=old[r['path']]
    if r['score']!=expected['score'] or r['boxes']!=expected['boxes'] or r['scores']!=expected['scores'] or r['ious']!=expected['ious']:diff.append({'path':r['path'],'score_delta':r['score']-expected['score'],'geometry_equal':r['boxes']==expected['boxes'],'all_scores_equal':r['scores']==expected['scores'],'ious_equal':r['ious']==expected['ious']})
   if stage=='validation':
    original_threshold=max(r['score'] for r in results if not r['label']);assert original_threshold==load(args.previous/f'det_fold{args.fold}/thresholds.json')['score']
   else:
    for r in results:
     expected=old[r['path']];assert (r['score']>original_threshold)==expected['detector_alarm'];assert any(s>original_threshold and u>=.5 for s,u in zip(r['scores'],r['ious']))==expected['localized']
   save(out/f'original_{stage}_reproduction.json',{'rows':len(results),'exact_all_scores_boxes_ious_match':not diff,'differences':diff,'threshold':original_threshold})
   assert not diff,'Original reproduction mismatch: stop before tuning'
   if stage=='held':original_verified=True;print('ORIGINAL_REPRODUCTION_EXACT_PASS',args.fold,len(results),flush=True)
  calls+=1;print('EVALUATION_COMPLETE',args.fold,arm,stage,len(results),flush=True);return results
 def audited_tune(head,features,labels):
  nonlocal tune_calls,positive_hash,label_hash
  assert original_verified;arm=['random','hard'][tune_calls];model=model_ref['model'];assert state_hash(model)==nonhead_hash and state_hash(model,True)==initial_head_hash
  assert len(labels)==plan['normal_roi_count']+plan['positive_roi_count'];assert int((labels==0).sum())==160;assert int((labels==1).sum())==plan['positive_roi_count'];assert not features.requires_grad
  pos=digest_tensor(features[labels==1]);lab=digest_tensor(labels)
  if tune_calls==0:positive_hash=pos;label_hash=lab
  else:assert pos==positive_hash and lab==label_hash,'Paired positives or sample ordering differs'
  generator=torch.Generator().manual_seed(42);batches=[(epoch+1,j+1,index) for epoch in range(3) for j,index in enumerate(torch.randperm(len(labels),generator=generator).split(32))];history=[]
  def log_head(module,inputs,output):
   epoch,batch,index=batches[len(history)]
   with torch.no_grad():loss=float(cross_entropy(output,labels[index]).detach().cpu())
   assert math.isfinite(loss);history.append({'step':len(history)+1,'epoch':epoch,'batch':batch,'samples':len(index),'loss':loss})
  hook=head.register_forward_hook(log_head);original_tune(head,features,labels);hook.remove();assert len(history)==len(batches);assert state_hash(model)==nonhead_hash
  torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in head.state_dict().items()},'arm':arm,'source_detector_sha256':plan['checkpoint_sha256'],'seed':42,'epochs':3,'trainable_module':'roi_heads.box_predictor.cls_score'},out/f'{arm}_cls_score.pt')
  with (out/f'{arm}_training.csv').open('w',encoding='utf-8-sig',newline='') as stream:w=csv.DictWriter(stream,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
  fit_plans.append({'arm':arm,'normal_roi_count':160,'positive_roi_count':plan['positive_roi_count'],'positive_feature_sha256':pos,'label_order_sha256':lab,'all_features_sha256':digest_tensor(features),'optimizer_steps':len(batches),'batch_order_sha256':hashlib.sha256(b''.join(i.numpy().tobytes() for _,_,i in batches)).hexdigest(),'nonhead_parameters_unchanged':True,'head_initialized_from_original':True,'trained_head_sha256':state_hash(model,True)});tune_calls+=1;print('ROI_TUNING_COMPLETE',args.fold,arm,'steps',len(batches),flush=True)
 supplied.sample=guarded_sample;supplied.training_features=mined_features;supplied.evaluate=audited_evaluate;supplied.tune=audited_tune;Image.open=guarded_open
 try:
  supplied.run(args);assert original_verified and tune_calls==2 and calls==6;assert counts['mining']==plan['effective_fit_images'] and counts['validation']==240 and counts['held']==600;assert len(mining_log)==160;assert fit_plans[0]['batch_order_sha256']==fit_plans[1]['batch_order_sha256'];assert state_hash(model_ref['model'])==nonhead_hash
  save(out/'mining_audit.json',mining_log);save(out/'paired_training_audit.json',{'fit_plans':fit_plans,'identical_positive_features_and_label_order':True,'identical_initial_cls_layer_and_batch_order':True,'non_cls_parameters_and_all_buffers_unchanged':True,'original_reproduced_before_tuning':True,'original_validation_test_or_excluded_fit_image_reads':0,'held_images_used_in_mining_or_tuning':0,'access_counts':counts,'checkpoint_sha256':plan['checkpoint_sha256'],'source_runner_sha256':sha(BASE/'compare_roi.py'),'normal_rois_per_arm':160,'normal_hard_random_same_box_count':sum(r['same_box'] for r in mining_log),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)});print('AUDITED_ROI_FOLD_COMPLETE',args.fold,flush=True)
 except Exception:
  out.mkdir(parents=True,exist_ok=True);(out/'error_original.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
if __name__=='__main__':main()
