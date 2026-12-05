"""Paired frozen-threshold evaluation; never tune on held predictions."""
from pathlib import Path
from collections import Counter
import csv,json,math,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from PIL import Image,ImageDraw,ImageFont
from preflight import BASE,PREV,STUDY,load,sha
OUT=BASE/'analysis';ARMS=['original','random','hard']
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def write(p,rows,fields=None):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows and not fields:return
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter;return inter/union if union>0 else 0.
def metrics(rs,arm):
 y=np.array([r['label'] for r in rs]);s=np.array([r[arm+'_score'] for r in rs]);a=np.array([bool(r[arm+'_alarm']) for r in rs]);tp=int(((y==1)&a).sum());fp=int(((y==0)&a).sum());fn=int(((y==1)&~a).sum());tn=int(((y==0)&~a).sum());p=tp+fn;n=fp+tn
 return {'arm':arm,'images':len(rs),'normal':n,'defects':p,'fp':fp,'fn':fn,'tp':tp,'tn':tn,'recall':tp/p if p else None,'fpr':fp/n if n else None,'precision':tp/(tp+fp) if tp+fp else None,'balanced_accuracy':.5*(tp/p+tn/n) if p and n else None,'auroc':float(roc_auc_score(y,s)) if p and n else None,'ap':float(average_precision_score(y,s)) if p else None}
def main():
 OUT.mkdir(exist_ok=True);protocol=load(BASE/'protocol_frozen.json');paired=[];validation=[];fold_metrics=[];calibrations=[];audits=[];distributions=[];mining_statistics=[]
 for fold in range(3):
  folder=BASE/f'roi_fold{fold}';audit=load(folder/'paired_training_audit.json');assert audit['original_reproduced_before_tuning'] and audit['non_cls_parameters_and_all_buffers_unchanged'];audits.append({'fold':fold,**audit});annotation={r['img_path']:r for r in load(BASE/f'fold{fold}.json')};mining=load(folder/'mining.json');assert len(mining)==160;assert all(r['scores'][0]>=r['scores'][1] for r in mining)
  for selection,index in [('hard',0),('random',1)]:
   values=np.array([r['scores'][index] for r in mining]);mining_statistics.append({'fold':fold,'selection':selection,'normal_images':160,'min':float(values.min()),'median':float(np.median(values)),'p90':float(np.quantile(values,.9)),'max':float(values.max()),'mean':float(values.mean()),'rois_with_old_classifier_score_gt05':int((values>.5).sum()),'hard_random_same_box_count':sum(r['boxes_448'][0]==r['boxes_448'][1] for r in mining)})
  for arm in ['random','hard']:
   for key in ['positive_feature_sha256','label_order_sha256','optimizer_steps','batch_order_sha256']:assert audit['fit_plans'][0][key]==audit['fit_plans'][1][key]
  tables={};thresholds={}
  for arm in ARMS:
   val=load(folder/f'{arm}_validation.json');held=load(folder/f'{arm}_held.json');t=val['threshold'];assert t==max(r['score'] for r in val['rows'] if not r['label']);assert len(val['rows'])==80 and len(held)==200
   assert {r['path'] for r in val['rows']}==set(protocol['folds'][fold]['val_paths']);assert {r['path'] for r in held}==set(protocol['folds'][fold]['held_paths']);tables[arm]={'validation':{r['path']:r for r in val['rows']},'held':{r['path']:r for r in held}};thresholds[arm]=t
   calibrations.append({'fold':fold,'arm':arm,'threshold':t,'normal_validation_n':40,'rule':'normal validation max,strict>'})
   for role,rs in [('validation',val['rows']),('held',held)]:
    for r in rs:
     ann=annotation[r['path']];assert int(ann['image_anomaly'])==r['label'];assert r['score']==max(r['scores'],default=0.);assert len(r['boxes'])==len(r['scores'])==len(r['ious']);computed=[max((iou(box,gt) for gt in ann['boxes_xyxy']),default=0.) for box in r['boxes']];assert all(abs(a-b)<2e-5 for a,b in zip(computed,r['ious']))
     if role=='held':assert r['alarm']==(r['score']>t) and r['localized']==any(s>t and u>=.5 for s,u in zip(r['scores'],computed))
    for label in [0,1]:
     scores=np.array([r['score'] for r in rs if r['label']==label]);distributions.append({'fold':fold,'arm':arm,'role':role,'label':label,'n':len(scores),'min':float(scores.min()),'median':float(np.median(scores)),'p90':float(np.quantile(scores,.9)),'max':float(scores.max()),'threshold':t})
  for role in ['validation','held']:
   records=[]
   for path in sorted(tables['original'][role]):
    ann=annotation[path];r={'img_path':path,'fold':fold,'object_name':ann['object_name'],'illumination':ann['illumination'],'label':int(ann['image_anomaly']),'detectable':ann['detectable'],'defect_type':ann['object_name'].rsplit('_',1)[0] if int(ann['image_anomaly']) else 'good','gt_boxes_json':json.dumps(ann['boxes_xyxy'])}
    for arm in ARMS:
     v=tables[arm][role][path];r.update({arm+'_score':v['score'],arm+'_threshold':thresholds[arm],arm+'_alarm':int(v['score']>thresholds[arm]),arm+'_localized':int(any(s>thresholds[arm] and u>=.5 for s,u in zip(v['scores'],v['ious']))),arm+'_boxes_json':json.dumps(v['boxes']),arm+'_box_scores_json':json.dumps(v['scores']),arm+'_ious_json':json.dumps(v['ious'])})
    records.append(r)
   for arm in ARMS:fold_metrics.append({'fold':fold,'role':role,**metrics(records,arm)})
   if role=='held':paired.extend(records)
   else:validation.extend(records)
 assert len(paired)==600 and len({r['img_path'] for r in paired})==600;assert Counter(r['label'] for r in paired)=={0:300,1:300}
 totals=[]
 for arm in ARMS:
  m=metrics(paired,arm);m['mean_within_fold_auroc']=float(np.mean([r['auroc'] for r in fold_metrics if r['arm']==arm and r['role']=='held']));visible=[r for r in paired if r['object_name'].startswith('hole') and str(r['detectable']).lower()=='true'];m['visible_hole_n']=len(visible);m['visible_hole_detected']=sum(r[arm+'_alarm'] for r in visible);m['visible_hole_localized']=sum(r[arm+'_localized'] for r in visible);totals.append(m)
 write(OUT/'combined_metrics.csv',totals);write(OUT/'fold_metrics.csv',fold_metrics);write(OUT/'paired_predictions_600.csv',paired);write(OUT/'paired_validation_240.csv',validation);write(OUT/'thresholds_by_fold.csv',calibrations);write(OUT/'score_distributions.csv',distributions);write(OUT/'mining_score_summary.csv',mining_statistics)
 holes=[]
 for obj in sorted({r['object_name'] for r in paired if r['object_name'].startswith('hole')}):
  rs=[r for r in paired if r['object_name']==obj];visible=[r for r in rs if str(r['detectable']).lower()=='true'];item={'object_name':obj,'fold':rs[0]['fold'],'images':len(rs),'visible_images':len(visible)}
  for arm in ARMS:item.update({arm+'_detected_all':sum(r[arm+'_alarm'] for r in rs),arm+'_detected_visible':sum(r[arm+'_alarm'] for r in visible),arm+'_localized_visible':sum(r[arm+'_localized'] for r in visible)})
  holes.append(item)
 write(OUT/'hole_specimens_10lights.csv',holes);fields=['img_path','object_name','fold','illumination','detectable']+[arm+suffix for arm in ARMS for suffix in ['_score','_threshold','_alarm','_localized']];write(OUT/'hole_per_light.csv',[{k:r[k] for k in fields} for r in paired if r['object_name'].startswith('hole')],fields)
 comparisons=[];localization_changes=[]
 for before,after in [('random','hard'),('original','hard'),('original','random')]:
  prefix=after+'_vs_'+before;gained=[r for r in visible_all(paired) if not r[before+'_localized'] and r[after+'_localized']];lost=[r for r in visible_all(paired) if r[before+'_localized'] and not r[after+'_localized']];object_delta={h['object_name']:h[after+'_localized_visible']-h[before+'_localized_visible'] for h in holes}
  comparisons.append({'comparison':prefix,'fp_before':next(r['fp'] for r in totals if r['arm']==before),'fp_after':next(r['fp'] for r in totals if r['arm']==after),'recovered_defects':sum(r['label'] and not r[before+'_alarm'] and r[after+'_alarm'] for r in paired),'newly_missed_defects':sum(r['label'] and r[before+'_alarm'] and not r[after+'_alarm'] for r in paired),'new_false_alarms':sum(not r['label'] and not r[before+'_alarm'] and r[after+'_alarm'] for r in paired),'resolved_false_alarms':sum(not r['label'] and r[before+'_alarm'] and not r[after+'_alarm'] for r in paired),'visible_hole_new_localized_images':len(gained),'visible_hole_lost_localized_images':len(lost),'new_localization_objects':len({r['object_name'] for r in gained}),'lost_localization_objects':len({r['object_name'] for r in lost}),'net_improved_hole_objects':sum(v>0 for v in object_delta.values()),'net_worsened_hole_objects':sum(v<0 for v in object_delta.values())})
  for change,rs in [('gained_localization',gained),('lost_localization',lost)]:
   for r in rs:localization_changes.append({'comparison':prefix,'change':change,**{k:r[k] for k in fields}})
 write(OUT/'paired_method_changes.csv',comparisons);write(OUT/'hole_localization_changes.csv',localization_changes,['comparison','change']+fields)
 # Conditional paired bootstrap, keeping ten lighting photos of each physical specimen together.
 byobj={o:[r for r in paired if r['object_name']==o] for o in {r['object_name'] for r in paired}};objects={label:sorted(o for o,rs in byobj.items() if rs[0]['label']==label) for label in [0,1]};rng=np.random.default_rng(42);cis=[]
 for before,after in [('random','hard'),('original','hard'),('original','random')]:
  values=[]
  for _ in range(1000):
   rs=[r for label in [0,1] for obj in rng.choice(objects[label],len(objects[label]),replace=True) for r in byobj[obj]];a=metrics(rs,before);b=metrics(rs,after);values.append([b[k]-a[k] for k in ['recall','fpr','balanced_accuracy']])
  q=np.quantile(values,[.025,.975],axis=0)
  for j,key in enumerate(['recall','fpr','balanced_accuracy']):cis.append({'comparison':after+'_vs_'+before,'metric':key,'ci95_low':q[0,j],'ci95_high':q[1,j],'resamples':1000,'unit':'paired official specimen,class stratified; conditional on fixed development models'})
 write(OUT/'paired_object_bootstrap.csv',cis)
 for relative,expected in protocol['source_artifact_sha256'].items():assert sha(BASE.parent/relative.replace('\\','/'))==expected
 save(OUT/'final_audit.json',{'all_three_folds_complete':True,'original_scores_boxes_ious_and_alarms_exactly_reproduced_before_tuning':True,'prior_checkpoints_and_predictions_unchanged':True,'normal_roi_count_each_arm_each_fold':160,'positive_vectors_labels_initial_head_and_batches_identical':True,'only_cls_score_updated_all_other_parameters_and_buffers_unchanged':True,'held_not_used_for_mining_training_or_threshold_selection':True,'original_validation_test_images_not_read':True,'all_box_iou_independently_verified':True,'paired_images':600,'normal':300,'defects':300,'visible_hole_images':39,'independent_hole_objects':4,'fold_audits':audits,'head_checkpoint_sha256':{f'roi_fold{f}/{arm}_cls_score.pt':sha(BASE/f'roi_fold{f}/{arm}_cls_score.pt') for f in range(3) for arm in ['random','hard']}})
 visuals(paired);print('ROI_ANALYSIS_COMPLETE',totals,comparisons,flush=True)
def visible_all(rows):return [r for r in rows if r['object_name'].startswith('hole') and str(r['detectable']).lower()=='true']
def visuals(rows):
 folder=OUT/'cases';folder.mkdir(exist_ok=True)
 try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
 except OSError:font=ImageFont.load_default()
 selected=[]
 for condition in ['gained','lost','new_fp','resolved_fp']:
  if condition=='gained':pool=[r for r in rows if r['hard_localized'] and not r['random_localized'] and r['object_name'].startswith('hole')]
  elif condition=='lost':pool=[r for r in rows if r['random_localized'] and not r['hard_localized'] and r['object_name'].startswith('hole')]
  else:pool=[r for r in rows if not r['label'] and r['hard_alarm']!=r['random_alarm'] and bool(r['hard_alarm'])==(condition=='new_fp')]
  seen=set()
  for r in sorted(pool,key=lambda r:(r['object_name'],r['illumination'])):
   if r['object_name'] in seen:continue
   selected.append((condition,r));seen.add(r['object_name'])
   if len(seen)==2:break
 for obj in sorted({r['object_name'] for r in rows if r['object_name'].startswith('hole')}):
  r=next(r for r in sorted(rows,key=lambda r:r['illumination']) if r['object_name']==obj and str(r['detectable']).lower()=='true')
  if not any(item[1]['img_path']==r['img_path'] for item in selected):selected.append(('hole_reference',r))
 index=[]
 for n,(change,r) in enumerate(selected):
  with Image.open(STUDY/'data'/r['img_path']) as im:original=im.convert('RGB')
  canvas=Image.new('RGB',(1500,610),'white');draw=ImageDraw.Draw(canvas);draw.text((8,5),f"{change} | {r['object_name']} | I{r['illumination']} | visible={r['detectable']}",fill='black',font=font)
  for j,arm in enumerate(ARMS):
   image=original.resize((480,480),Image.Resampling.BILINEAR);d=ImageDraw.Draw(image)
   for box in json.loads(r['gt_boxes_json']):d.rectangle(tuple(v*480/1024 for v in box),outline='#ff3030',width=2)
   for box,score in zip(json.loads(r[arm+'_boxes_json']),json.loads(r[arm+'_box_scores_json'])):
    if score>r[arm+'_threshold']:d.rectangle(tuple(v*480/1024 for v in box),outline='#00dd66',width=2)
   canvas.paste(image,(j*500,50));draw.text((j*500+5,540),f"{arm}: s={r[arm+'_score']:.6f} t={r[arm+'_threshold']:.6f}",fill='black',font=font);draw.text((j*500+5,570),f"alarm={r[arm+'_alarm']} localized={r[arm+'_localized']}",fill='black',font=font)
  name=f'case_{n+1:02}.jpg';canvas.save(folder/name,quality=92);index.append({'file':name,'img_path':r['img_path'],'comparison':'hard_vs_random','change':change})
 write(folder/'index.csv',index,['file','img_path','comparison','change'])
if __name__=='__main__':main()
