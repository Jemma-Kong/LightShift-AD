"""Pair the six fixed development runs; never select a new threshold on held predictions."""
from collections import defaultdict,Counter
import ast,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from PIL import Image,ImageDraw,ImageFont
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205';OUT=BASE/'analysis'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows and fields is None:return
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def save(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(rs,size):
 y=np.array([int(r['label']) for r in rs]);a=np.array([int(r[f'predicted_{size}']) for r in rs]);s=np.array([float(r[f'score_{size}']) for r in rs]);tp=int(((y==1)&(a==1)).sum());tn=int(((y==0)&(a==0)).sum());fp=int(((y==0)&(a==1)).sum());fn=int(((y==1)&(a==0)).sum());p=tp+fn;n=tn+fp
 return {'size':size,'images':len(rs),'normal':n,'defects':p,'tp':tp,'tn':tn,'fp':fp,'fn':fn,'recall':tp/p if p else None,'fpr':fp/n if n else None,'fnr':fn/p if p else None,'precision':tp/(tp+fp) if tp+fp else None,'balanced_accuracy':.5*(tp/p+tn/n) if p and n else None,'accuracy':(tp+tn)/len(rs),'auroc':float(roc_auc_score(y,s)) if p and n else None,'ap':float(average_precision_score(y,s)) if p else None}
def main():
 OUT.mkdir(exist_ok=True);protocol=json.loads((BASE/'protocol_frozen.json').read_text(encoding='utf-8'));annotations=json.loads((BASE/'开发标注.json').read_text(encoding='utf-8'));ann={r['img_path']:r for r in annotations if r['role']=='train'};data={224:{},448:{}};fold_metrics=[];audits=[]
 for size in [224,448]:
  for fold in [0,1,2]:
   folder=BASE/f'dev_{size}_fold{fold}';meta=json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'));audit=json.loads((folder/'access_audit.json').read_text(encoding='utf-8'));threshold=json.loads((folder/'threshold_frozen_before_held.json').read_text(encoding='utf-8'))['threshold'];held=read(folder/'held_predictions.csv');assert len(held)==200
   assert meta['train_rows']==protocol['fold_plans'][fold]['train_rows'] and meta['validation_rows']==protocol['fold_plans'][fold]['validation_rows'];assert audit['original_validation_or_test_image_reads']==0 and audit['outer_held_feature_reads_during_fit']==0
   for r in held:
    path=r['img_path'];assert path in ann and path not in data[size];assert ann[path]['development_fold']==fold;assert int(r['image_anomaly'])==int(ann[path]['image_anomaly']);assert float(r['threshold'])==threshold;assert int(r['predicted'])==int(float(r['score'])>threshold);data[size][path]=r
   audits.append({'size':size,'fold':fold,**audit});fold_metrics.append({'fold':fold,**meta['outer_metrics'],'size':size,'epochs_run':len(read(folder/'training/training.csv')),'threshold':threshold})
  assert set(data[size])==set(ann)
 pairs=[]
 for path in sorted(ann):
  a,b=data[224][path],data[448][path];r=ann[path];label=int(r['image_anomaly']);pa=int(a['predicted']);pb=int(b['predicted']);boxes=r['boxes_xyxy'];boxshort=min((min(x2-x1,y2-y1) for x1,y1,x2,y2 in boxes),default=None)
  with Image.open(STUDY/'data'/path) as im:w,h=im.size
  if label:change={(0,1):'recovered_defect',(1,0):'newly_missed_defect',(0,0):'still_missed_defect',(1,1):'detected_both'}[pa,pb]
  else:change={(0,1):'new_false_alarm',(1,0):'resolved_false_alarm',(1,1):'false_alarm_both',(0,0):'normal_both'}[pa,pb]
  pairs.append({'img_path':path,'object_name':r['object_name'],'development_fold':r['development_fold'],'illumination':r['illumination'],'defect_type':r['object_name'].rsplit('_',1)[0] if label else 'good','label':label,'detectable':r['detectable'],'score_224':float(a['score']),'threshold_224':float(a['threshold']),'predicted_224':pa,'score_448':float(b['score']),'threshold_448':float(b['threshold']),'predicted_448':pb,'change':change,'boxes_xyxy_json':json.dumps(boxes),'smallest_box_short_side_original':boxshort,'smallest_box_short_side_224':min((min((x2-x1)*224/w,(y2-y1)*224/h) for x1,y1,x2,y2 in boxes),default=None),'smallest_box_short_side_448':min((min((x2-x1)*448/w,(y2-y1)*448/h) for x1,y1,x2,y2 in boxes),default=None)})
 write(OUT/'all_paired_predictions.csv',pairs);write(OUT/'fold_metrics.csv',fold_metrics)
 for change in ['recovered_defect','newly_missed_defect','still_missed_defect','new_false_alarm','resolved_false_alarm','false_alarm_both']:
  write(OUT/(change+'s.csv'),[r for r in pairs if r['change']==change],list(pairs[0]))
 combined=[]
 for size in [224,448]:
  rs=[r for r in fold_metrics if r['size']==size];m=metrics(pairs,size);m['mean_within_fold_auroc']=float(np.mean([r['auroc'] for r in rs]));m['pooled_auroc_interpretation']='Secondary descriptive result; probability scales differ across three independently fitted models';combined.append(m)
 write(OUT/'combined_metrics.csv',combined)
 breakdown=[]
 for key in ['development_fold','illumination','defect_type','detectable','object_name']:
  for value in sorted({str(r[key]) for r in pairs}):
   subset=[r for r in pairs if str(r[key])==value]
   for size in [224,448]:breakdown.append({'group_key':key,'group_value':value,**metrics(subset,size)})
 write(OUT/'breakdowns.csv',breakdown)
 transitions=Counter(r['change'] for r in pairs)
 assert combined[0]['fn']-combined[1]['fn']==transitions['recovered_defect']-transitions['newly_missed_defect']
 assert combined[1]['fp']-combined[0]['fp']==transitions['new_false_alarm']-transitions['resolved_false_alarm']
 save(OUT/'paired_transitions.json',dict(transitions))
 # Paired resampling by physical object_name; repeated measurements stay together.
 rng=np.random.default_rng(42);objects={label:sorted({r['object_name'] for r in pairs if r['label']==label}) for label in [0,1]};byobj={obj:[r for r in pairs if r['object_name']==obj] for values in objects.values() for obj in values};values=[]
 for _ in range(2000):
  sampled=[r for label in [0,1] for obj in rng.choice(objects[label],len(objects[label]),replace=True) for r in byobj[obj]];a=metrics(sampled,224);b=metrics(sampled,448);values.append([b[k]-a[k] for k in ['recall','fpr','balanced_accuracy','accuracy']])
 q=np.quantile(values,[.025,.975],axis=0);differences=[]
 for j,key in enumerate(['recall','fpr','balanced_accuracy','accuracy']):differences.append({'metric':key,'delta_448_minus_224':combined[1][key]-combined[0][key],'ci_95_low':float(q[0,j]),'ci_95_high':float(q[1,j]),'resamples':2000,'unit':'paired official object_name stratified by binary label; conditional on fixed fitted fold models, not a retraining uncertainty estimate'})
 write(OUT/'paired_object_bootstrap.csv',differences)
 assert all(sha(STUDY/p)==h for p,h in protocol['source_artifact_sha256'].items());save(OUT/'final_audit.json',{'all_six_runs_complete':True,'paired_images_per_resolution':600,'normal':300,'defects':300,'official_objects':60,'all_600_images_predicted_exactly_once_per_size':True,'all_600_pairs_same_fold_and_ground_truth':True,'original_validation_and_test_images_not_used':True,'all_source_artifacts_unchanged':True,'thresholds_inner_validation_only':True,'detectable_false_defects_kept':sum(r['label']==1 and r['detectable']=='False' for r in pairs),'fit_access_audits':audits,'box_annotations_not_used_in_model_fit':True})
 visuals(pairs);print('RESOLUTION_ANALYSIS_COMPLETE',combined,dict(transitions),flush=True)

def visuals(pairs):
 folder=OUT/'cases';folder.mkdir(exist_ok=True)
 try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
 except OSError:font=ImageFont.load_default()
 index=[]
 for change in ['recovered_defect','newly_missed_defect','new_false_alarm','resolved_false_alarm','still_missed_defect']:
  chosen=sorted([r for r in pairs if r['change']==change],key=lambda r:(r['object_name'],r['illumination']));selected=[];seen=set()
  for r in chosen:
   if r['object_name'] in seen:continue
   selected.append(r);seen.add(r['object_name'])
   if len(selected)==3:break
  for n,r in enumerate(selected):
   with Image.open(STUDY/'data'/r['img_path']) as im:original=im.convert('RGB');w,h=original.size
   canvas=Image.new('RGB',(1440,570),'white');draw=ImageDraw.Draw(canvas);draw.text((12,8),f"{change} | {r['object_name']} | I{r['illumination']} | detectable={r['detectable']}",fill='black',font=font)
   for j,size in enumerate([224,448]):
    image=original.resize((size,size),Image.Resampling.BILINEAR).resize((448,448),Image.Resampling.NEAREST);d=ImageDraw.Draw(image)
    for x1,y1,x2,y2 in json.loads(r['boxes_xyxy_json']):d.rectangle((x1*448/w,y1*448/h,x2*448/w,y2*448/h),outline='#ff3333',width=2)
    canvas.paste(image,(12+j*480,60));draw.text((12+j*480,515),f"{size}: p={r[f'score_{size}']:.5f}, t={r[f'threshold_{size}']:.5f}, alarm={r[f'predicted_{size}']}",fill='black',font=font)
   # Detail uses original coordinates and identical crop for both sides; never used for training.
   boxes=json.loads(r['boxes_xyxy_json'])
   if boxes:
    x1,y1,x2,y2=boxes[0];pad=max(16,int(max(x2-x1,y2-y1)));box=(max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad));crop=original.crop(box);crop.thumbnail((448,448));canvas.paste(crop,(972,60));draw.text((972,515),'原图缺陷局部，仅供查看',fill='black',font=font)
   name=f'{change}_{n+1}.jpg';canvas.save(folder/name,quality=92);index.append({'file':name,'img_path':r['img_path'],'change':change,'enhancement':'none; displayed model input resized with nearest-neighbor for inspection; red ground-truth boxes added after predictions'})
 write(folder/'index.csv',index,['file','img_path','change','enhancement'])

if __name__=='__main__':main()
