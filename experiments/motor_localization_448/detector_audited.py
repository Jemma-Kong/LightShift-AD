"""Audit-only wrapper; preserve the exact incoming detector, optimizer and fixed12epoch run."""
import argparse,csv,hashlib,json,sys,traceback
from datetime import datetime,timezone
from pathlib import Path
import torch
from PIL import Image
import detector_run as supplied
BASE=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def tensors_hash(items):
 h=hashlib.sha256()
 for key,value in items:h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--study-root',type=Path,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--out',type=Path,required=True);args,_=p.parse_known_args();root=args.study_root.resolve();out=args.out.resolve();protocol=json.loads((BASE/'protocol_frozen.json').read_text(encoding='utf-8'));plan=protocol['fold_plans'][args.fold]
 assert sha(BASE/'detector_run.py')==protocol['source']['files']['detector_run.py'];assert sha(BASE/f'fold{args.fold}.json')==protocol['source']['files'][f'fold{args.fold}.json']
 torch.set_num_threads(6);torch.cuda.reset_peak_memory_stats();original_detector=supplied.detector;original_sample=supplied.sample;original_predict=supplied.predict;original_open=Image.open
 allowed={k:set(plan[k+'_paths']) for k in ['fit','val','held']};allpaths={str((root/'data'/r['img_path']).resolve()) for r in json.loads((BASE/f'fold{args.fold}.json').read_text(encoding='utf-8'))};model_ref={};pending=[];stage=None;steps=0;image_reads=0;counts={k:0 for k in allowed};seen={k:set() for k in allowed};validation_result=None;train_writer=None;stream=None;frozen_before={};bn_before={};start_time=datetime.now(timezone.utc).isoformat()
 def guarded_open(fp,*a,**kw):
  nonlocal image_reads
  if isinstance(fp,(str,Path)) and Path(fp).resolve().is_relative_to((root/'data').resolve()):assert str(Path(fp).resolve()) in allpaths,'Original validation/test or mask image read forbidden';image_reads+=1
  return original_open(fp,*a,**kw)
 def audited_detector(*a,**kw):
  nonlocal train_writer,stream,frozen_before,bn_before
  model=original_detector(*a,**kw);model_ref['model']=model
  frozen_before={k:v.detach().cpu().clone() for k,v in model.named_parameters() if not v.requires_grad};bn_before={k:v.detach().cpu().clone() for k,v in model.named_buffers() if any(k.endswith(s) for s in ['running_mean','running_var','num_batches_tracked'])}
  assert not any(v.requires_grad for k,v in model.named_parameters() if k.startswith(('backbone.body.conv1.','backbone.body.bn1.','backbone.body.layer1.','backbone.body.layer2.','backbone.body.layer3.')))
  trainable={group:sum(v.numel() for k,v in model.named_parameters() if v.requires_grad and k.startswith(prefix)) for group,prefix in [('layer4','backbone.body.layer4.'),('FPN','backbone.fpn.'),('RPN','rpn.'),('ROI','roi_heads.')]};assert all(trainable.values())
  save(out/'run_configuration.json',{'start_utc':start_time,'source_commit':'23da918','source_runner_sha256':sha(BASE/'detector_run.py'),'fold_json_sha256':sha(BASE/f'fold{args.fold}.json'),'study_root':str(root),'fold':args.fold,'seed':42,'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,'gpu':torch.cuda.get_device_name(0),'cpu_threads':torch.get_num_threads(),'epochs':12,'batch_size':2,'effective_fit_images':plan['effective_fit_images'],'trainable_parameters_by_group':trainable,'optimizer':'Original AdamW lr0.0002, weight_decay default0.01','source_recipe_changed':False,'epochs_or_checkpoints_selected_using_held':False})
  stream=(out/'training_steps.csv').open('w',encoding='utf-8-sig',newline='');train_writer=csv.DictWriter(stream,fieldnames=['step','epoch','batch_in_epoch','images','loss_classifier','loss_box_reg','loss_objectness','loss_rpn_box_reg','loss_total']);train_writer.writeheader()
  def log_step(model,inputs,output):
   nonlocal steps
   if not model.training:return
   assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d));assert len(pending)==len(inputs[0])
   loss={k:float(v.detach().cpu()) for k,v in output.items()};assert all(__import__('math').isfinite(v) for v in loss.values());nsteps=(plan['effective_fit_images']+1)//2;steps+=1
   train_writer.writerow({'step':steps,'epoch':(steps-1)//nsteps+1,'batch_in_epoch':(steps-1)%nsteps+1,'images':len(pending),**loss,'loss_total':sum(loss.values())});pending.clear()
   if steps%50==0:stream.flush()
  model.register_forward_hook(log_step);return model
 def guarded_sample(row,data_root,device):
  current='fit' if model_ref['model'].training else stage
  assert current in allowed and row['img_path'] in allowed[current],('Illegal sample access',current,row['img_path'])
  if current=='fit':assert str(row['detectable']).lower()!='false';pending.append(row['img_path'])
  counts[current]+=1;seen[current].add(row['img_path']);return original_sample(row,data_root,device)
 def audited_predict(model,rows,data_root,device):
  nonlocal stage,validation_result
  paths={r['img_path'] for r in rows}
  if paths==allowed['val']:stage='val'
  else:
   assert paths==allowed['held'] and validation_result is not None;stage='held';threshold=json.loads((out/'thresholds.json').read_text());expected={key:max(r[key] for r in validation_result if not r['label']) for key in ['score','baseline']};assert threshold==expected
   save(out/'threshold_freeze_audit.json',{'frozen_before_held_utc':datetime.now(timezone.utc).isoformat(),'thresholds':threshold,'validation_normal_images':sum(not r['label'] for r in validation_result),'held_predictions_not_yet_run':True})
  result=original_predict(model,rows,data_root,device)
  if stage=='val':validation_result=result
  return result
 supplied.detector=audited_detector;supplied.sample=guarded_sample;supplied.predict=audited_predict;Image.open=guarded_open
 try:
  supplied.main();stream.flush();stream.close();model=model_ref['model'];state=model.state_dict();frozen_same=all(torch.equal(state[k].cpu(),v) for k,v in frozen_before.items());bn_same=all(torch.equal(state[k].cpu(),v) for k,v in bn_before.items());assert frozen_same and bn_same
  expected_steps=12*((plan['effective_fit_images']+1)//2);assert steps==expected_steps and counts['fit']==12*plan['effective_fit_images'];assert counts['val']==80 and counts['held']==200;assert all(seen[k]==allowed[k] for k in allowed)
  save(out/'access_and_parameter_audit.json',{'source_algorithm_unchanged':True,'original_validation_and_test_image_reads':0,'outer_held_or_inner_validation_image_reads_during_fit':0,'excluded_invisible_fit_image_reads':0,'fit_image_reads':counts['fit'],'validation_image_reads':counts['val'],'held_image_reads':counts['held'],'unique_fit_images':len(seen['fit']),'all_original_image_opens':image_reads,'optimizer_steps':steps,'fixed_epochs_completed':12,'frozen_prefix_parameters_exactly_unchanged':frozen_same,'all_BN_running_statistics_exactly_unchanged':bn_same,'initial_frozen_prefix_sha256':tensors_hash(frozen_before.items()),'initial_BN_buffer_sha256':tensors_hash(bn_before.items()),'detector_checkpoint_sha256':sha(out/'detector.pt'),'held_read_only_after_threshold_freeze':True,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'finished_utc':datetime.now(timezone.utc).isoformat()});print('AUDITED_DETECTOR_FOLD_COMPLETE',args.fold,'steps',steps,flush=True)
 except Exception:
  if stream and not stream.closed:stream.flush();stream.close()
  out.mkdir(parents=True,exist_ok=True);(out/'error_original.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
if __name__=='__main__':main()
