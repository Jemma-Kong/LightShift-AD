"""Independent frozen-score/box verification and paired development results."""
from collections import Counter,defaultdict
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from PIL import Image,ImageDraw,ImageFont
BASE=Path(__file__).resolve().parent;OUT=BASE/'analysis';STUDY=BASE.parent/'motor_unsup_20261205'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write(p,rows,fields=None):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows and fields is None:return
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
 return h.hexdigest()
def iou(a,b):
 intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
 return intersection/union if union>0 else 0.
def metrics(rows,model):
 y=np.array([r['label'] for r in rows]);a=np.array([int(r[model+'_alarm']) for r in rows]);s=np.array([r[model+'_score'] for r in rows]);tp=int(((y==1)&(a==1)).sum());fp=int(((y==0)&(a==1)).sum());fn=int(((y==1)&(a==0)).sum());tn=int(((y==0)&(a==0)).sum());p=tp+fn;n=fp+tn
 return {'model':model,'images':len(rows),'normal':n,'defects':p,'fp':fp,'fn':fn,'tp':tp,'tn':tn,'recall':tp/p if p else None,'fpr':fp/n if n else None,'precision':tp/(tp+fp) if tp+fp else None,'balanced_accuracy':.5*(tp/p+tn/n) if p and n else None,'auroc':float(roc_auc_score(y,s)) if p and n else None,'ap':float(average_precision_score(y,s)) if p else None}
def main():
 OUT.mkdir(exist_ok=True);protocol=load(BASE/'protocol_frozen.json');pairs=[];fold_tables=[];by_object=[];thresholds=[];audits=[];all_val=[]
 for fold in range(3):
  folder=BASE/f'det_fold{fold}';assert (folder/'access_and_parameter_audit.json').exists();audit=load(folder/'access_and_parameter_audit.json');assert audit['fixed_epochs_completed']==12 and audit['outer_held_or_inner_validation_image_reads_during_fit']==0 and audit['original_validation_and_test_image_reads']==0
  audits.append({'fold':fold,**audit});rows=load(BASE/f'fold{fold}.json');lookup={r['img_path']:r for r in rows};threshold=load(folder/'thresholds.json');val=load(folder/'val.json');held=load(folder/'held.json');assert len(val)==80 and len(held)==200
  assert {r['path'] for r in val}==set(protocol['fold_plans'][fold]['val_paths']);assert {r['path'] for r in held}==set(protocol['fold_plans'][fold]['held_paths'])
  for model,key in [('baseline','baseline'),('detector','score')]:assert threshold[key]==max(r[key] for r in val if not r['label'])
  thresholds.append({'fold':fold,'baseline_threshold':threshold['baseline'],'detector_threshold':threshold['score'],'rule':'max inner-validation normal score, strict greater-than','normal_validation_images':40})
  for role,results in [('validation',val),('held',held)]:
   output=[]
   for r in results:
    ann=lookup[r['path']];assert r['label']==int(ann['image_anomaly']) and float(r['baseline'])==float(ann['baseline']);assert len(r['boxes'])==len(r['scores'])==len(r['ious']);assert math.isfinite(r['score']) and all(math.isfinite(x) for box in r['boxes'] for x in box)
    assert r['score']==(max(r['scores']) if r['scores'] else 0.)
    recomputed=[max((iou(box,truth) for truth in ann['boxes_xyxy']),default=0.) for box in r['boxes']];assert all(abs(a-b)<2e-5 for a,b in zip(recomputed,r['ious']))
    assert r['baseline_alarm']==(r['baseline']>threshold['baseline']);assert r['detector_alarm']==(r['score']>threshold['score']);localized=any(s>threshold['score'] and overlap>=.5 for s,overlap in zip(r['scores'],recomputed));assert r['localized']==localized
    if r['label']:change={(False,True):'recovered_defect',(True,False):'newly_missed_defect',(False,False):'missed_both',(True,True):'detected_both'}[r['baseline_alarm'],r['detector_alarm']]
    else:change={(False,True):'new_false_alarm',(True,False):'resolved_false_alarm',(False,False):'normal_both',(True,True):'false_alarm_both'}[r['baseline_alarm'],r['detector_alarm']]
    item={'img_path':r['path'],'object_name':r['object'],'fold':fold,'illumination':r['light'],'label':r['label'],'detectable':r['detectable'],'defect_type':r['object'].rsplit('_',1)[0] if r['label'] else 'good','baseline_score':r['baseline'],'detector_score':r['score'],'baseline_threshold':threshold['baseline'],'detector_threshold':threshold['score'],'baseline_alarm':int(r['baseline_alarm']),'detector_alarm':int(r['detector_alarm']),'localized':int(localized),'change':change,'gt_boxes_json':json.dumps(ann['boxes_xyxy']),'predicted_boxes_json':json.dumps(r['boxes']),'box_scores_json':json.dumps(r['scores']),'box_max_ious_json':json.dumps(recomputed),'above_threshold_box_count':sum(s>threshold['score'] for s in r['scores'])};output.append(item)
   for model in ['baseline','detector']:fold_tables.append({'fold':fold,'role':role,**metrics(output,model)})
   if role=='held':pairs.extend(output)
   else:all_val.extend(output)
 assert len(pairs)==600 and len({r['img_path'] for r in pairs})==600;assert len({r['object_name'] for r in pairs})==60
 write(OUT/'paired_predictions_600.csv',pairs);write(OUT/'paired_validation_240.csv',all_val);write(OUT/'fold_metrics.csv',fold_tables);write(OUT/'thresholds_by_fold.csv',thresholds)
 distributions=[]
 for fold in range(3):
  for role,rs in [('validation',all_val),('held',pairs)]:
   for label in [0,1]:
    subset=[r for r in rs if r['fold']==fold and r['label']==label]
    for model in ['baseline','detector']:
     values=np.array([r[model+'_score'] for r in subset]);distributions.append({'fold':fold,'role':role,'label':label,'model':model,'n':len(values),'min':float(values.min()),'q25':float(np.quantile(values,.25)),'median':float(np.median(values)),'q75':float(np.quantile(values,.75)),'max':float(values.max()),'threshold':subset[0][model+'_threshold']})
 write(OUT/'score_distributions.csv',distributions)
 totals=[]
 for model in ['baseline','detector']:
  m=metrics(pairs,model);m['mean_within_fold_auroc']=float(np.mean([r['auroc'] for r in fold_tables if r['model']==model and r['role']=='held']));totals.append(m)
 write(OUT/'combined_metrics.csv',totals);transitions=Counter(r['change'] for r in pairs);save(OUT/'paired_transitions.json',dict(transitions))
 for change in ['recovered_defect','newly_missed_defect','missed_both','new_false_alarm','resolved_false_alarm']:
  write(OUT/(change+'s.csv'),[r for r in pairs if r['change']==change],list(pairs[0]))
 holes=[]
 for obj in sorted({r['object_name'] for r in pairs if r['object_name'].startswith('hole')}):
  rs=[r for r in pairs if r['object_name']==obj];assert len(rs)==10;visible=[r for r in rs if str(r['detectable']).lower()=='true'];holes.append({'object_name':obj,'fold':rs[0]['fold'],'images':len(rs),'visible_images':len(visible),'baseline_detected_10_lights':sum(r['baseline_alarm'] for r in rs),'detector_detected_10_lights':sum(r['detector_alarm'] for r in rs),'baseline_detected_visible':sum(r['baseline_alarm'] for r in visible),'detector_detected_visible':sum(r['detector_alarm'] for r in visible),'detector_localized_visible_iou05':sum(r['localized'] for r in visible),'detector_localized_all':sum(r['localized'] for r in rs),'recovered':sum(r['change']=='recovered_defect' for r in rs),'newly_missed':sum(r['change']=='newly_missed_defect' for r in rs)})
 write(OUT/'hole_specimens_10lights.csv',holes)
 fields=['object_name','fold','illumination','detectable','baseline_score','detector_score','baseline_threshold','detector_threshold','baseline_alarm','detector_alarm','localized','change']
 write(OUT/'hole_per_light.csv',[{k:r[k] for k in fields} for r in pairs if r['object_name'].startswith('hole')],fields)
 breakdown=[]
 for key in ['illumination','defect_type','detectable','object_name']:
  for value in sorted({str(r[key]) for r in pairs}):
   subset=[r for r in pairs if str(r[key])==value]
   for model in ['baseline','detector']:breakdown.append({'group_key':key,'group_value':value,**metrics(subset,model),'localized_images':sum(r['localized'] for r in subset) if model=='detector' else None})
 write(OUT/'breakdowns.csv',breakdown)
 # Class-stratified paired specimen bootstrap; conditional on the three fitted models.
 byobj={o:[r for r in pairs if r['object_name']==o] for o in {r['object_name'] for r in pairs}};objects={label:sorted(o for o,rs in byobj.items() if rs[0]['label']==label) for label in [0,1]};rng=np.random.default_rng(42);values=[]
 for _ in range(1000):
  sampled=[r for label in [0,1] for obj in rng.choice(objects[label],len(objects[label]),replace=True) for r in byobj[obj]];a=metrics(sampled,'baseline');b=metrics(sampled,'detector');values.append([b[k]-a[k] for k in ['recall','fpr','balanced_accuracy']])
 q=np.quantile(values,[.025,.975],axis=0);write(OUT/'paired_object_bootstrap.csv',[{'metric':key,'detector_minus_baseline':totals[1][key]-totals[0][key],'ci95_low':q[0,j],'ci95_high':q[1,j],'unit':'class-stratified official specimen, paired; conditional on fixed threefold models','resamples':1000} for j,key in enumerate(['recall','fpr','balanced_accuracy'])])
 for relative,expected in protocol['source_artifact_sha256'].items():assert sha(BASE.parent/relative.replace('\\','/'))==expected
 localization={'hole_objects':len(holes),'hole_images':sum(r['images'] for r in holes),'visible_hole_images':sum(r['visible_images'] for r in holes),'visible_hole_baseline_detected':sum(r['baseline_detected_visible'] for r in holes),'visible_hole_detector_detected':sum(r['detector_detected_visible'] for r in holes),'visible_hole_detector_localized':sum(r['detector_localized_visible_iou05'] for r in holes),'interpretation':'Any above-threshold predicted box IoU>=0.5 to any GT box, per image. Not all holes/boxes covered.'};save(OUT/'localization_summary.json',localization)
 save(OUT/'final_audit.json',{'three_folds_complete':True,'paired_original_train_images':600,'normal':300,'defects':300,'original_validation_test_images_not_used':True,'same_actual_classifier_folds_and_scores':True,'original_source_and_previous_results_unchanged':True,'thresholds_validation_normal_only':True,'all_stored_iou_and_localized_flags_independently_recomputed':True,'fit_audits':audits,'checkpoint_sha256':{f'det_fold{f}/detector.pt':sha(BASE/f'det_fold{f}/detector.pt') for f in range(3)},'visible_hole_image_count':localization['visible_hole_images'],'invisible_defect_images_retained_in_held':sum(str(r['detectable']).lower()=='false' for r in pairs)})
 visuals(pairs);print('LOCALIZATION_ANALYSIS_COMPLETE',totals,localization,dict(transitions),flush=True)

def visuals(pairs):
 folder=OUT/'cases';folder.mkdir(exist_ok=True)
 try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
 except OSError:font=ImageFont.load_default()
 selected=[]
 for kind in ['recovered_defect','newly_missed_defect','new_false_alarm','resolved_false_alarm','missed_both']:
  seen=set()
  for r in sorted([r for r in pairs if r['change']==kind],key=lambda r:(not r['object_name'].startswith('hole'),r['object_name'],r['illumination'])):
   if r['object_name'] in seen:continue
   selected.append(r);seen.add(r['object_name'])
   if len(seen)==2:break
 # Always show one case from each held hole specimen, including failures.
 for obj in sorted({r['object_name'] for r in pairs if r['object_name'].startswith('hole')}):
  rs=[r for r in pairs if r['object_name']==obj and str(r['detectable']).lower()=='true'];r=sorted(rs,key=lambda r:(-r['localized'],r['illumination']))[0]
  if r not in selected:selected.append(r)
 index=[]
 for n,r in enumerate(selected):
  with Image.open(STUDY/'data'/r['img_path']) as im:image=im.convert('RGB').resize((640,640),Image.Resampling.BILINEAR)
  draw=ImageDraw.Draw(image)
  for box in json.loads(r['gt_boxes_json']):draw.rectangle(tuple(v*640/1024 for v in box),outline='#ff3030',width=2)
  for box,s in zip(json.loads(r['predicted_boxes_json']),json.loads(r['box_scores_json'])):
   if s>r['detector_threshold']:draw.rectangle(tuple(v*640/1024 for v in box),outline='#00dd66',width=2)
  canvas=Image.new('RGB',(1000,710),'white');canvas.paste(image,(0,60));d=ImageDraw.Draw(canvas);d.text((8,5),f"{r['change']} | {r['object_name']} | I{r['illumination']} | visible={r['detectable']}",fill='black',font=font)
  notes=[f"分类器: score={r['baseline_score']:.5f}",f"阈值={r['baseline_threshold']:.5f}",f"alarm={r['baseline_alarm']}",f"检测器: score={r['detector_score']:.5f}",f"阈值={r['detector_threshold']:.5f}",f"alarm={r['detector_alarm']}",f"localized IoU>=0.5: {r['localized']}",'红框：已有真值标注','绿框：超过冻结阈值的预测框']
  for j,line in enumerate(notes):d.text((660,80+j*36),line,fill='black',font=font)
  name=f'case_{n+1:02}.jpg';canvas.save(folder/name,quality=92);index.append({'file':name,'img_path':r['img_path'],'change':r['change'],'localized':r['localized']})
 write(folder/'index.csv',index,['file','img_path','change','localized'])
if __name__=='__main__':main()
