"""Post-timing only: references/GT audits, raw repeats, batch latency and accuracy summaries."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,platform,subprocess,sys,os
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parent;ROOT=BASE.parent;OUT=BASE/'analysis'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ranks(values):
 order=sorted(range(len(values)),key=lambda i:values[i]);result=[0.]*len(values);i=0
 while i<len(order):
  j=i+1
  while j<len(order) and values[order[j]]==values[order[i]]:j+=1
  for k in range(i,j):result[order[k]]=(i+1+j)/2
  i=j
 return result
def main():
 OUT.mkdir(exist_ok=True);status=load(BASE/'job_status.json');assert len(status)==18 and all(r['exit_code']==0 for r in status);timings=[];deviations=[];accuracy=[];canonical={};stability=[];all_predictions=[];raw_by_key={}
 refs={fold:{r['img_path']:r for r in read(BASE/f'initial224_fold{fold}.csv')} for fold in range(3)};target={fold:{r['path']:r for r in read(BASE/'reference_paired.csv') if int(r['fold'])==fold} for fold in range(3)};croprefs={fold:{r['path']:r for r in read(BASE/f'reference_crop_fold{fold}.csv')} for fold in range(3)};cpu={fold:{r['path']:r for r in read(BASE/f'crop_rebuild_timed/held{fold}.csv')} for fold in range(3)};annotation={fold:{r['img_path']:r for r in load(BASE/f'fold{fold}.json')} for fold in range(3)}
 for job in status:
  fold,path,repeat=job['fold'],job['path'],job['repeat'];folder=BASE/'runs'/job['name'];timing=load(folder/'timing.json');pred=load(folder/'predictions.json');assert len(pred)==200 and {r['path'] for r in pred}==set(refs[fold]);assert timing['batch_size']==1 and timing['reference_files_read_during_worker']==0
  assert timing['review_count']==(40 if path=='B' else 0) and timing['detector_calls']==(40 if path=='B' else 0);assert timing['png_read_count']==(240 if path=='B' else 200) and timing['measured_png_opens']==timing['png_read_count']
  assert abs(timing['batch_seconds']*timing['throughput_images_per_second']-200)<1e-6
  if path=='B':
   released=[r for r in pred if not r['initial_alarm']];a=ranks([r['initial_score'] for r in released]);b=ranks([-r['center_brightness'] for r in released]);priority={r['path']:.75*x+.25*y for r,x,y in zip(released,a,b)};selected={k for k in sorted(priority,key=lambda p:(-priority[p],p))[:40]};assert selected=={r['path'] for r in pred if r['review']}
  for r in pred:
   initial=refs[fold][r['path']];expected=target[fold][r['path']];assert r['initial_alarm']==int(r['initial_score']>r['initial_threshold']);assert r['final_alarm']==int(r['initial_alarm'] or (r['review'] and (r['crop_score'] or 0)>timing['crop_threshold'])) if path=='B' else r['final_alarm']==r['initial_alarm']
   assert not(r['review'] and r['initial_alarm']);assert r['crop_executed']<=r['review'];geometry_diff=None
   if r['review']:
    expectedbox=annotation[fold][r['path']]['candidate'];expectedbox=expectedbox[0] if expectedbox else None;geometry_diff=(r['candidate']!=expectedbox)
   deviation={'fold':fold,'path_arm':path,'repeat':repeat,'path':r['path'],'initial_reference_score':float(initial['score']),'actual_initial_score':r['initial_score'],'initial_score_delta':r['initial_score']-float(initial['score']),'initial_alarm_changed':bool(r['initial_alarm'])!=bool(int(initial['predicted'])),'reference_review':expected['score75_dark25_pick']=='True' if path=='B' else False,'actual_review':bool(r['review']),'review_changed':bool(r['review'])!=(expected['score75_dark25_pick']=='True') if path=='B' else False,'reference_final_alarm':expected['score75_dark25_alarm']=='True' if path=='B' else bool(int(initial['predicted'])),'actual_final_alarm':bool(r['final_alarm']),'final_alarm_changed':bool(r['final_alarm'])!=(expected['score75_dark25_alarm']=='True' if path=='B' else bool(int(initial['predicted']))),'candidate_geometry_changed':geometry_diff,'actual_low_score':r['crop_score'],'frozen_cpu_reference_low_score':float(croprefs[fold][r['path']]['low']) if r['review'] else None,'rebuilt_cpu_low_score':float(cpu[fold][r['path']]['low']) if r['review'] else None,'gpu_minus_rebuilt_cpu_low':r['crop_score']-float(cpu[fold][r['path']]['low']) if r['review'] else None};deviations.append(deviation)
   all_predictions.append({'fold':fold,'path_arm':path,'repeat':repeat,'label':int(initial['image_anomaly']),**r})
  fp=sum(r['final_alarm'] and int(refs[fold][r['path']]['image_anomaly'])==0 for r in pred);fn=sum(not r['final_alarm'] and int(refs[fold][r['path']]['image_anomaly'])==1 for r in pred);accuracy.append({'fold':fold,'path':path,'repeat':repeat,'images':200,'normal':100,'defects':100,'fp':fp,'fn':fn,'recall':(100-fn)/100,'fpr':fp/100,'review_count':sum(r['review'] for r in pred),'crop_executed_count':sum(r['crop_executed'] for r in pred)})
  timings.append({'fold':fold,'path':path,'repeat':repeat,'batch_seconds':timing['batch_seconds'],'ms_per_image':timing['milliseconds_per_input'],'throughput_ips':timing['throughput_images_per_second'],'peak_allocated_mib':timing['peak_allocated_bytes']/2**20,'peak_reserved_mib':timing['peak_reserved_bytes']/2**20,'initial_phase_ms':timing['initial_phase_ms'],'initial_png_decode_ms':timing['initial_png_read_decode_ms'],'initial_compute_ms':timing['initial_preprocess_transfer_infer_score_ms'],'brightness_ms':timing['brightness_ms'],'batch_sort_ms':timing['batch_sort_ms'],'review_png_decode_ms':timing['review_png_reread_decode_ms'],'review_detector_ms':timing['review_detector_ms'],'review_crop_ms':timing['review_crop_low_ms'],'compute_p95_ms':timing['per_image_total_compute_p95_ms'],'batch_final_ready_p95_ms':timing['batch_release_final_ready_p95_ms'],'cuda_init_seconds':timing['cuda_context_init_seconds'],'model_load_seconds':sum(timing['model_loading'].values()),'warmup_seconds':timing['warmup_seconds'],'whole_process_wall_seconds':job['whole_process_wall_seconds'],'review_count':timing['review_count'],'crop_calls':timing['crop_encoder_calls']})
  raw_by_key[fold,path,repeat]=pred
 for fold in range(3):
  for path in ['A','B']:
   first={r['path']:r for r in raw_by_key[fold,path,1]};canonical[fold,path]=list(first.values())
   for repeat in [2,3]:
    rs=raw_by_key[fold,path,repeat];stability.append({'fold':fold,'path':path,'repeat_compared_to1':repeat,'max_initial_score_delta':max(abs(r['initial_score']-first[r['path']]['initial_score']) for r in rs),'review_set_changed_images':sum(r['review']!=first[r['path']]['review'] for r in rs),'final_alarm_changed_images':sum(r['final_alarm']!=first[r['path']]['final_alarm'] for r in rs)})
 grouped=defaultdict(list)
 for r in timings:grouped[r['fold'],r['path']].append(r)
 summaries=[]
 for key,rs in sorted(grouped.items()):
  d={'fold':key[0],'path':key[1],'repeats':len(rs)}
  for name in ['batch_seconds','ms_per_image','throughput_ips','peak_allocated_mib','peak_reserved_mib','compute_p95_ms','batch_final_ready_p95_ms','initial_png_decode_ms','initial_compute_ms','brightness_ms','batch_sort_ms','review_png_decode_ms','review_detector_ms','review_crop_ms','model_load_seconds','warmup_seconds']:
   v=np.array([r[name] for r in rs]);d[name+'_mean']=float(v.mean());d[name+'_sd']=float(v.std(ddof=1));d[name+'_min']=float(v.min());d[name+'_max']=float(v.max())
  summaries.append(d)
 global_summary=[]
 for path in ['A','B']:
  rs=[r for r in timings if r['path']==path];total=sum(r['batch_seconds'] for r in rs);acc=[r for r in accuracy if r['path']==path and r['repeat']==1];global_summary.append({'path':path,'measured_batches':len(rs),'batch_seconds_mean':total/len(rs),'batch_seconds_sd':float(np.std([r['batch_seconds'] for r in rs],ddof=1)),'ms_per_image':total*1000/(len(rs)*200),'throughput_ips':len(rs)*200/total,'peak_allocated_mib_max':max(r['peak_allocated_mib'] for r in rs),'peak_reserved_mib_max':max(r['peak_reserved_mib'] for r in rs),'unique_images_for_accuracy':600,'normal':300,'defects':300,'fp':sum(r['fp'] for r in acc),'fn':sum(r['fn'] for r in acc),'reviewed_unique_images':sum(r['review_count'] for r in acc),'crop_encoder_calls_repeat1':sum(r['crop_executed_count'] for r in acc)})
 write(OUT/'all_timing_repeats.csv',timings);write(OUT/'per_fold_timing_summary.csv',summaries);write(OUT/'overall_timing_and_accuracy.csv',global_summary);write(OUT/'accuracy_by_job.csv',accuracy);write(OUT/'reference_deviations_all.csv',deviations);write(OUT/'reference_alarm_or_route_changes.csv',[r for r in deviations if r['review_changed'] or r['final_alarm_changed']]);write(OUT/'repeat_stability.csv',stability);write(OUT/'all_measured_predictions.csv',all_predictions)
 # One canonical repeat only for paired accuracy; never count repeated images as new samples.
 pairs=[]
 for fold in range(3):
  a={r['path']:r for r in canonical[fold,'A']};b={r['path']:r for r in canonical[fold,'B']}
  for path in a:
   x,y=a[path],b[path];truth=int(refs[fold][path]['image_anomaly']);pairs.append({'fold':fold,'path':path,'label':truth,'A_alarm':x['final_alarm'],'B_initial_alarm':y['initial_alarm'],'B_alarm':y['final_alarm'],'B_review':y['review'],'B_crop_executed':y['crop_executed'],'A_initial_score':x['initial_score'],'B_initial_score':y['initial_score'],'B_crop_score':y['crop_score'],'recovered_defect':int(truth and not x['final_alarm'] and y['final_alarm']),'recovered_by_crop':int(truth and not y['initial_alarm'] and y['final_alarm']),'new_false_alarm':int(not truth and not x['final_alarm'] and y['final_alarm']),'new_missed_defect':int(truth and x['final_alarm'] and not y['final_alarm'])})
 write(OUT/'paired_decisions_600.csv',pairs)
 protocol=load(BASE/'protocol_frozen.json')
 for relative,expected in protocol['source_artifact_sha256'].items():assert sha(ROOT/relative.replace('\\','/'))==expected
 for name,expected in load(BASE/'execution_code_frozen.json')['source_code_sha256'].items():assert sha(BASE/name)==expected
 provenance=load(ROOT/'motor_unsup_20261205/data_provenance.json');hashes={r['path']:r['sha256'] for r in provenance['files']}
 for path in {r['path'] for r in pairs}:assert sha(ROOT/'motor_unsup_20261205/data'/path)==hashes[path]
 save(OUT/'final_audit.json',{'all_18_jobs_success':True,'three_folds_three_A_and_three_B_each':True,'models_separate_fresh_processes':True,'batch_size_1':True,'real_initial_detector_and_low_crop_networks_run':True,'reference_or_GT_read_by_timed_workers':False,'B_always_40_detector_reviews':True,'ranking_rule_independently_verified':True,'references_only_used_after_measurement':True,'checkpoint_head_threshold_and_execution_source_sha_unchanged':True,'600_original_train_image_sha_verified':True,'initial_alarm_reference_differences':sum(r['initial_alarm_changed'] for r in deviations),'final_alarm_reference_differences':sum(r['final_alarm_changed'] for r in deviations),'review_membership_reference_differences':sum(r['review_changed'] for r in deviations),'selected_candidate_geometry_reference_differences':sum(bool(r['candidate_geometry_changed']) for r in deviations),'repeat_final_decision_differences':sum(r['final_alarm_changed_images'] for r in stability),'repeat_route_differences':sum(r['review_set_changed_images'] for r in stability),'unique_accuracy_images':600,'CPU_head_rebuild_frozen_before_GPU':'yes,only fit+inner validation','scope':'Development chain reproduction and same-machine warm filesystem timing, not cold disk or independent model evaluation.'})
 hardware={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'nvidia_smi':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()};save(OUT/'hardware.json',hardware)
 print('RUNTIME_ANALYSIS_COMPLETE',global_summary,'REFERENCE_FINAL_ALARM_DIFF',sum(r['final_alarm_changed'] for r in deviations),flush=True)
if __name__=='__main__':main()
