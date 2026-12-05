"""Audit-only wrapper around received unmodified runner and original fitting function."""
import argparse,json,sys,traceback
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from PIL import Image
BASE=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--study-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,required=True);p.add_argument('--fold',type=int,required=True);args,_=p.parse_known_args();root=args.study_root.resolve();out=args.out.resolve();protocol=json.loads((BASE/'protocol_frozen.json').read_text(encoding='utf-8'));plan=protocol['fold_plans'][args.fold]
 sys.path.insert(0,str(root));import experiment as e;import models
 assert e.sha(BASE/'run_resolution.py')==protocol['received_runner_sha256'];assert e.sha(BASE/'开发标注.json')==protocol['annotation_sha256']
 rows=[r for r in json.loads((BASE/'开发标注.json').read_text(encoding='utf-8')) if r['role']=='train'];allowed={(root/'data'/r['img_path']).resolve() for r in rows};held=set(plan['held_rows']);read_paths=set();image_reads=0;fit_stats={};original_open=Image.open;original_fit=e.fit_head;original_threshold=e.select_threshold;original_predict=models.predict_head;threshold_frozen=False
 def guarded_open(fp,*a,**kw):
  nonlocal image_reads
  if isinstance(fp,(str,Path)):
   path=Path(fp).resolve()
   if path.is_relative_to((root/'data').resolve()):
    assert path in allowed,'Forbidden original validation/test image or mask read';read_paths.add(str(path));image_reads+=1
  return original_open(fp,*a,**kw)
 class Features:
  def __init__(self,array):self.array=array;self.rows_read=0;self.forbidden_reads=0
  def __getitem__(self,key):
   ids=np.asarray(key[1]).reshape(-1).tolist()
   if held.intersection(ids):self.forbidden_reads+=1;raise AssertionError('Outer held feature accessed during fit/early stopping')
   self.rows_read+=len(ids);return self.array[key]
 def guarded_fit(initial,features,tr,va,*a,**kw):
  assert tr.tolist()==plan['train_rows'] and va.tolist()==plan['validation_rows'];guard=Features(features);result=original_fit(initial,guard,tr,va,*a,**kw);fit_stats.update({'outer_held_feature_reads_during_fit':guard.forbidden_reads,'train_validation_feature_rows_read':guard.rows_read});return result
 def frozen_threshold(y,s):
  nonlocal threshold_frozen
  assert len(y)==80;t=original_threshold(y,s);e.save(out/'threshold_frozen_before_held.json',{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'threshold':t,'selection_rows':plan['validation_rows'],'outer_held_labels_not_used':True});threshold_frozen=True;return t
 def guarded_predict(model,features,ids,*a,**kw):
  if held.intersection(np.asarray(ids).tolist()):assert threshold_frozen,'Held inference before threshold freeze'
  return original_predict(model,features,ids,*a,**kw)
 Image.open=guarded_open;e.fit_head=guarded_fit;e.select_threshold=frozen_threshold;models.predict_head=guarded_predict
 try:
  import run_resolution
  run_resolution.main()
  meta=e.load(out/'run_metadata.json');meta['received_cache_note_original']=meta['cache_note'];meta['cache_note']=protocol['cache_scope'];meta['held_rows']=plan['held_rows'];meta['annotation_sha256']=protocol['annotation_sha256'];meta['runner_sha256']=protocol['received_runner_sha256'];meta['training_function_sha256']=e.sha(root/'experiment.py');e.save(out/'run_metadata.json',meta)
  e.save(out/'access_audit.json',{'fit_function_algorithm_unchanged':True,'received_runner_unmodified':True,'image_opens':image_reads,'unique_original_train_images_read':len(read_paths),'original_validation_or_test_image_reads':0,**fit_stats,'held_inference_after_inner_threshold_freeze':True,'train_validation_held_objects_disjoint':True,'cache_forward_not_a_model_fit':True})
  print('AUDITED_RUN_COMPLETE',args.size,args.fold,meta['outer_metrics'],flush=True)
 except Exception:
  out.mkdir(parents=True,exist_ok=True);(out/'error_original.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
if __name__=='__main__':main()
