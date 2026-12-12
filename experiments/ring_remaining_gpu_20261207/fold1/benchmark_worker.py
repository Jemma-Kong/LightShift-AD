"""Fresh-process batch1 timing; input manifests contain paths only, never reference scores/GT."""
import argparse,csv,json,time,sys
from pathlib import Path
import torch
from PIL import Image
from runtime_models import initial_score,first_candidate,low_crop,crop_score,brightness,select_review,load_models

def run_batch(config,models,path):
 torch.cuda.synchronize();started=time.perf_counter();records=[];read_ms=0.;initial_ms=0.;brightness_ms=0.;review_read_ms=0.;detector_ms=0.;crop_ms=0.;sorting_ms=0.;detector_calls=0;crop_calls=0
 for image_path in config['paths']:
  row_start=time.perf_counter();s=time.perf_counter()
  with Image.open(Path(config['image_root'])/image_path) as source:image=source.convert('RGB')
  decode=(time.perf_counter()-s)*1000;read_ms+=decode;s=time.perf_counter();score=initial_score(models['classifier'],image);torch.cuda.synchronize();infer=(time.perf_counter()-s)*1000;initial_ms+=infer;alarm=score>models['initial_threshold'];gray_ms=0.;gray=None
  if path=='B' and not alarm:s=time.perf_counter();gray=brightness(image);gray_ms=(time.perf_counter()-s)*1000;brightness_ms+=gray_ms
  records.append({'path':image_path,'initial_score':score,'initial_threshold':models['initial_threshold'],'initial_alarm':int(alarm),'center_brightness':gray,'score_rank':None,'darkness_rank':None,'priority':None,'review':0,'candidate':None,'crop_window':None,'crop_score':None,'crop_executed':0,'final_alarm':int(alarm),'initial_decode_ms':decode,'initial_compute_ms':infer,'brightness_ms':gray_ms,'initial_stage_ms':(time.perf_counter()-row_start)*1000,'initial_ready_ms':(time.perf_counter()-started)*1000,'review_decode_ms':0.,'detector_ms':0.,'crop_preprocess_infer_score_ms':0.,'review_stage_ms':0.,'queue_wait_ms':0.,'final_ready_ms':(time.perf_counter()-started)*1000})
  image.close()
 initial_end=time.perf_counter();selected=set();selection_ready_ms=(initial_end-started)*1000
 if path=='B':
  s=time.perf_counter();selected=select_review(records);sorting_ms=(time.perf_counter()-s)*1000;selection_ready_ms=(time.perf_counter()-started)*1000
  for row in records:
   if not row['initial_alarm']:row['final_ready_ms']=selection_ready_ms
  # Review selected images in the same original input order, after the batch ranking gate.
  for row in records:
   if row['path'] not in selected:continue
   row['review']=1;row['queue_wait_ms']=(time.perf_counter()-started)*1000-row['initial_ready_ms'];review_start=time.perf_counter();s=time.perf_counter()
   with Image.open(Path(config['image_root'])/row['path']) as source:image=source.convert('RGB')
   row['review_decode_ms']=(time.perf_counter()-s)*1000;review_read_ms+=row['review_decode_ms'];s=time.perf_counter();box=first_candidate(models['detector'],image);torch.cuda.synchronize();row['detector_ms']=(time.perf_counter()-s)*1000;detector_ms+=row['detector_ms'];detector_calls+=1;row['candidate']=box
   if box is not None:
    s=time.perf_counter();crop,window=low_crop(image,box);score=crop_score(models['crop'],crop,models['coef'],models['intercept']);torch.cuda.synchronize();row['crop_preprocess_infer_score_ms']=(time.perf_counter()-s)*1000;crop_ms+=row['crop_preprocess_infer_score_ms'];row['crop_window']=list(window);row['crop_score']=score;row['crop_executed']=1;row['final_alarm']=int(score>models['crop_threshold']);crop_calls+=1;crop.close()
   else:row['crop_score']=0.
   image.close();row['review_stage_ms']=(time.perf_counter()-review_start)*1000;row['final_ready_ms']=(time.perf_counter()-started)*1000
 torch.cuda.synchronize();elapsed=time.perf_counter()-started
 assert len(records)==200 and len(selected)==(40 if path=='B' else 0);assert detector_calls==(40 if path=='B' else 0)
 return records,{'batch_seconds':elapsed,'milliseconds_per_input':elapsed*1000/200,'throughput_images_per_second':200/elapsed,'initial_phase_ms':(initial_end-started)*1000,'initial_png_read_decode_ms':read_ms,'initial_preprocess_transfer_infer_score_ms':initial_ms,'brightness_ms':brightness_ms,'batch_sort_ms':sorting_ms,'selection_ready_ms':selection_ready_ms,'review_png_reread_decode_ms':review_read_ms,'review_detector_ms':detector_ms,'review_crop_low_ms':crop_ms,'review_count':len(selected),'detector_calls':detector_calls,'crop_encoder_calls':crop_calls,'png_read_count':200+len(selected),'initial_compute_p95_ms':float(__import__('numpy').quantile([r['initial_compute_ms'] for r in records],.95)),'per_image_total_compute_p95_ms':float(__import__('numpy').quantile([r['initial_compute_ms']+r['detector_ms']+r['crop_preprocess_infer_score_ms'] for r in records],.95)),'batch_release_final_ready_p95_ms':float(__import__('numpy').quantile([r['final_ready_ms'] for r in records],.95))}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--path',choices=['A','B'],required=True);p.add_argument('--repeat',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);config=json.loads(a.config.read_text(encoding='utf-8'));torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
 # The timed worker is handed only image paths and model configuration. References and fold GT are forbidden.
 opens=[];forbidden=Path(config['reference_input_directory']).resolve();allowed_reads={str(a.config.resolve())}
 def audit(event,args):
  if event=='open' and isinstance(args[0],(str,bytes)):
   candidate=Path(args[0]).resolve()
   if candidate.parent==forbidden and (candidate.name.startswith(('reference_','initial224_','fold'))):raise AssertionError('Frozen reference/GT read by runtime worker')
   if candidate.suffix.lower()=='.png':opens.append(str(candidate))
 sys.addaudithook(audit)
 cuda_start=time.perf_counter();torch.cuda.init();torch.cuda.synchronize();cuda_seconds=time.perf_counter()-cuda_start;models,loading=load_models(config,a.path)
 warm_start=time.perf_counter();warm_records,warm_summary=run_batch(config,models,a.path);warm_seconds=time.perf_counter()-warm_start;del warm_records
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();opens_before=len(opens);records,result=run_batch(config,models,a.path);result.update({'fold':config['fold'],'path':a.path,'repeat':a.repeat,'cuda_context_init_seconds':cuda_seconds,'model_loading':loading,'warmup_seconds':warm_seconds,'warmup_full_batches':1,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'current_allocated_bytes':torch.cuda.memory_allocated(),'measured_png_opens':len(opens)-opens_before,'batch_size':1,'cache_policy':'OS cache not flushed; decode every PNG on each initial pass; B reopens40 selected PNGs; only scalar scores/brightness retained, no decoded image cache','timed_scope':'Wall-clock from first PNG open through final alarm objects, including IO/decode, preprocessing, real CUDA models, scalar transfer, brightness, batch ranking and review. Model loading, warmup, head rebuild and report serialization excluded.','reference_files_read_during_worker':0,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'crop_threshold':models.get('crop_threshold'),'initial_threshold':models['initial_threshold']})
 assert result['measured_png_opens']==result['png_read_count']
 (a.out/'predictions.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');(a.out/'timing.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 with (a.out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print('RUNTIME_BATCH_COMPLETE',config['fold'],a.path,a.repeat,result['batch_seconds'],result['peak_allocated_bytes'],result['review_count'],flush=True)
if __name__=='__main__':main()
