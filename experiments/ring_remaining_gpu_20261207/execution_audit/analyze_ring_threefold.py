"""Assess fixed three-fold evidence, including post-hoc mask/crop diagnostics."""
from pathlib import Path
import collections,csv,hashlib,json,statistics
import numpy as np
from PIL import Image
from scipy import ndimage

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
OUT=S/'analysis';OUT.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(p,rr):
    if not rr:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def metrics(ys,pp):
    pos=sum(ys);neg=len(ys)-pos;tp=sum(y and p for y,p in zip(ys,pp));fp=sum(not y and p for y,p in zip(ys,pp));fn=pos-tp;tn=neg-fp
    return dict(images=len(ys),normal=neg,defect=pos,TP=tp,FP=fp,FN=fn,TN=tn,FPR=fp/neg,FNR=fn/pos,recall=tp/pos,precision=tp/(tp+fp) if tp+fp else None,accuracy=(tp+tn)/len(ys),balanced_accuracy=(tp/pos+tn/neg)/2)
def changes(ref,initial,final,selected):
    assert all(not a or b for a,b in zip(initial,final))
    missed=[i for i,r in enumerate(ref) if r['image_anomaly']=='1' and not initial[i]]
    recovered=[ref[i] for i in missed if final[i]]
    new_fp=[r for r,a,b in zip(ref,initial,final) if r['image_anomaly']=='0' and not a and b]
    covered=sum(selected[i] for i in missed)
    return {'review_count':sum(selected),'initial_misses':len(missed),'selected_initial_misses':covered,'miss_selection_recall':covered/len(missed) if missed else None,'unselected_initial_misses':len(missed)-covered,'best_possible_final_FN':len(missed)-covered,'recovered_images':[r['img_path'] for r in recovered],'recovered_objects':sorted({r['object_name'] for r in recovered}),'new_FP_images':[r['img_path'] for r in new_fp],'new_FP_objects':sorted({r['object_name'] for r in new_fp})}
def stats(values):return {'mean':statistics.mean(values),'sd':statistics.stdev(values),'min':min(values),'max':max(values)}
fold_results=[];all_cases=[];all_runtime=[];mask_rows=[];object_rows=[];light_rows=[];all_ys=[];all_a=[];all_b=[];seen_paths=set();seen_objects=set()
for fold in range(3):
    root=BASE/'ring_fold0_20261206/input' if fold==0 else S/f'run/fold{fold}'
    initial=root/f'fold{fold}_initial';local=root/f'fold{fold}_local';timing=root/f'fold{fold}_timing'
    ref=read(local/'paired_200.csv');assert len(ref)==200
    assert not seen_paths&{r['img_path'] for r in ref};seen_paths.update(r['img_path'] for r in ref)
    objects={r['object_name'] for r in ref};assert len(objects)==20 and not seen_objects&objects;seen_objects.update(objects)
    ys=[int(r['image_anomaly']) for r in ref];aa=[int(r['initial_alarm']) for r in ref];bb=[int(r['final_alarm']) for r in ref];sel=[int(r['review']) for r in ref]
    change=changes(ref,aa,bb,sel);threshold=load(local/'summary.json')['threshold']
    offline={'A':metrics(ys,aa),'B':metrics(ys,bb),'changes':change,'initial_threshold':load(initial/'summary.json')['threshold'],'crop_threshold':threshold}
    predictions={};runs=[];perf={}
    for rep in range(1,4):
        for arm in 'AB':
            folder=timing/f'{arm}{rep}';pred=load(folder/'predictions.json');t=load(folder/'timing.json');guard=load(folder/'read_guard.json')
            assert guard['status']=='complete' and not guard['denied']
            assert [p['path'] for p in pred]==[r['img_path'] for r in ref]
            assert t['measured_png_opens']==(200 if arm=='A' else 240)
            assert t['detector_calls']==(0 if arm=='A' else 40)
            predictions[arm,rep]=pred
            actual=[p['final_alarm'] for p in pred];first=[p['initial_alarm'] for p in pred];selected=[p['review'] for p in pred]
            rr={'fold':fold,'arm':arm,'repeat':rep,'metrics':metrics(ys,actual),'offline_initial_alarm_differences':sum(a!=b for a,b in zip(first,aa)),'offline_final_alarm_differences':sum(a!=b for a,b in zip(actual,aa if arm=='A' else bb)),'initial_score_max_abs_delta':max(abs(p['initial_score']-float(r['initial_score'])) for p,r in zip(pred,ref)),'timing':t}
            if arm=='B':
                rr['changes']=changes(ref,first,actual,selected);rr['routing_symmetric_difference']=sum(a!=b for a,b in zip(selected,sel))
            runs.append(rr);all_runtime.append(rr)
    for arm in 'AB':
        tt=[r['timing'] for r in runs if r['arm']==arm]
        perf[arm]={k:stats([t[k] for t in tt]) for k in ['milliseconds_per_input','batch_seconds','throughput_images_per_second','peak_allocated_bytes','peak_reserved_bytes','initial_png_read_decode_ms','initial_preprocess_transfer_infer_score_ms','review_png_reread_decode_ms','review_detector_ms','review_crop_low_ms','initial_compute_p95_ms','per_image_total_compute_p95_ms','batch_release_final_ready_p95_ms']}
        perf[arm]['repeated_decisions_identical']=all([p['final_alarm'] for p in predictions[arm,1]]==[p['final_alarm'] for p in predictions[arm,k]] for k in [2,3])
        perf[arm]['repeated_routes_identical']=all([p['review'] for p in predictions[arm,1]]==[p['review'] for p in predictions[arm,k]] for k in [2,3])
    perf['B_over_A_walltime']=perf['B']['milliseconds_per_input']['mean']/perf['A']['milliseconds_per_input']['mean']
    result={'fold':fold,'initial_execution_origin':'historical supplied CPU checkpoint' if fold==0 else 'new GPU checkpoint trained in this run','offline':offline,'runtime':runs,'performance':perf}
    fold_results.append(result);save(OUT/f'fold{fold}_result.json',result)
    all_ys.extend(ys);all_a.extend(aa);all_b.extend(bb)
    for i,row in enumerate(ref):
        item={'fold':fold,**{k:row[k] for k in ['img_path','object_name','illumination','image_anomaly','detectable']},'initial_score':row['initial_score'],'initial_alarm':aa[i],'review':sel[i],'crop_score':row['crop_score'],'crop_threshold':threshold,'final_alarm':bb[i]}
        for arm in 'AB':
            for rep in range(1,4):
                p=predictions[arm,rep][i]
                for k in ['initial_score','initial_alarm','review','crop_score','final_alarm']:item[f'{arm}{rep}_{k}']=p[k]
        all_cases.append(item)
        p=predictions['B',1][i]
        # Only descriptive diagnostics AFTER all models/thresholds/held predictions.
        if row['image_anomaly']!='1' or p['initial_alarm'] or not p['review']:continue
        d={'fold':fold,'img_path':row['img_path'],'object_name':row['object_name'],'illumination':row['illumination'],'detectable':row['detectable'],'final_alarm':p['final_alarm'],'crop_score':p['crop_score'],'crop_threshold':threshold,'score_margin':p['crop_score']-threshold,'candidate':json.dumps(p['candidate']),'crop_window':json.dumps(p['crop_window']),'mask_available':bool(row['mask_path']),'GT_pixels':None,'GT_fraction_in_crop':None,'candidate_max_GT_bbox_IoU':None,'low_resampled_mask_pixels_ge128':None,'low_resampled_mask_pixels_gt0':None,'low_resampled_mask_max':None}
        if row['mask_path']:
            with Image.open(root/'data'/row['mask_path']) as im:mask=np.asarray(im.convert('L'))>=128
            total=int(mask.sum());d['GT_pixels']=total
            components,_=ndimage.label(mask,structure=np.ones((3,3)))
            boxes=[[x.start,y.start,x.stop,y.stop] for y,x in ndimage.find_objects(components)]
            if p['candidate']:
                x,y,X,Y=p['candidate'];area=(X-x)*(Y-y);ious=[]
                for u,v,U,V in boxes:
                    inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v));union=area+(U-u)*(V-v)-inter
                    ious.append(inter/union if union else 0.)
                d['candidate_max_GT_bbox_IoU']=max(ious,default=0.)
            if p['crop_window']:
                x,y,X,Y=map(int,p['crop_window']);d['GT_fraction_in_crop']=int(mask[y:Y,x:X].sum())/total if total else 0.
                h,w=mask.shape;binary=Image.fromarray(mask.astype(np.uint8)*255)
                low=binary.resize((224,224),Image.Resampling.BILINEAR)
                arr=np.asarray(low.resize((96,96),Image.Resampling.BILINEAR,box=(x*224/w,y*224/h,X*224/w,Y*224/h)))
                d.update(low_resampled_mask_pixels_ge128=int((arr>=128).sum()),low_resampled_mask_pixels_gt0=int((arr>0).sum()),low_resampled_mask_max=int(arr.max()))
        mask_rows.append(d)
    for obj in sorted(objects):
        ids=[i for i,r in enumerate(ref) if r['object_name']==obj]
        item={'fold':fold,'object_name':obj,'images':len(ids),'normal':sum(not ys[i] for i in ids),'defect':sum(ys[i] for i in ids),'selected_initial_misses':sum(ys[i] and not aa[i] and sel[i] for i in ids),'recovered':sum(ys[i] and not aa[i] and bb[i] for i in ids),'new_FP':sum(not ys[i] and not aa[i] and bb[i] for i in ids)}
        for arm,pp in [('offline_A',aa),('offline_B',bb),('runtime_A1',[p['final_alarm'] for p in predictions['A',1]]),('runtime_B1',[p['final_alarm'] for p in predictions['B',1]])]:
            item[arm+'_FP']=sum(not ys[i] and pp[i] for i in ids);item[arm+'_FN']=sum(ys[i] and not pp[i] for i in ids)
        object_rows.append(item)
    for light in sorted({r['illumination'] for r in ref}):
        ids=[i for i,r in enumerate(ref) if r['illumination']==light]
        light_rows.append({'fold':fold,'illumination':light,'normal':sum(not ys[i] for i in ids),'defect':sum(ys[i] for i in ids),'A_FP':sum(not ys[i] and aa[i] for i in ids),'A_FN':sum(ys[i] and not aa[i] for i in ids),'B_FP':sum(not ys[i] and bb[i] for i in ids),'B_FN':sum(ys[i] and not bb[i] for i in ids),'selected_misses':sum(ys[i] and not aa[i] and sel[i] for i in ids),'recovered':sum(ys[i] and not aa[i] and bb[i] for i in ids)})
assert len(seen_paths)==600 and len(seen_objects)==60 and sum(all_ys)==290
summary={'folds':fold_results,'pooled_offline':{'A':metrics(all_ys,all_a),'B':metrics(all_ys,all_b)},'unique_held_images':600,'unique_held_objects':60,'normal':310,'defect':290,'historical_fold0_frozen':True,'diagnostics':'Mask/crop diagnostics are post-hoc using GPU B1 boxes and immutable GT masks, never used for fitting/threshold/selection. Resampled mask support is a geometric estimate, not a proof of visual detectability. Initial fold0 CPU history differs from new GPU folds1/2. Cross-validation development on previously observed600 images, not a new blind external test.'}
supp_root=S/'same_session/fold0/fold0_timing';supp_runs=[]
historical_ref=read(BASE/'ring_fold0_20261206/input/fold0_local/paired_200.csv')
for arm in 'AB':
    for rep in [1,2,3]:
        folder=supp_root/f'{arm}{rep}';pred=load(folder/'predictions.json');timing=load(folder/'timing.json');guard=load(folder/'read_guard.json')
        assert guard['status']=='complete' and not guard['denied']
        assert [p['path'] for p in pred]==[r['img_path'] for r in historical_ref]
        ys=[int(r['image_anomaly']) for r in historical_ref]
        supp_runs.append({'fold':0,'arm':arm,'repeat':rep,'metrics':metrics(ys,[p['final_alarm'] for p in pred]),'timing':timing,'offline_alarm_differences':sum(p['final_alarm']!=int(r['initial_alarm' if arm=='A' else 'final_alarm']) for p,r in zip(pred,historical_ref))})
supp_perf={arm:{k:stats([r['timing'][k] for r in supp_runs if r['arm']==arm]) for k in ['milliseconds_per_input','batch_seconds','peak_allocated_bytes','throughput_images_per_second']} for arm in 'AB'}
summary['same_session_fold0']={'runs':supp_runs,'performance':supp_perf,'note':'Six supplemental frozen-model measurements; historical main table untouched. Cross-session timing differences must not be interpreted as fold/algorithm speed improvements.'}
save(OUT/'same_session_fold0.json',summary['same_session_fold0'])
save(OUT/'threefold_results.json',summary)
write(OUT/'paired_600.csv',all_cases);write(OUT/'by_object.csv',object_rows);write(OUT/'by_illumination.csv',light_rows);write(OUT/'selected_miss_crop_diagnostics.csv',mask_rows)
table=[]
for result in fold_results:
    f=result['fold'];o=result['offline'];c=o['changes'];p=result['performance']
    table.append({'fold':f,'normal':o['A']['normal'],'defect':o['A']['defect'],'A_FP':o['A']['FP'],'A_FN':o['A']['FN'],'selected_misses':c['selected_initial_misses'],'misses_not_selected':c['unselected_initial_misses'],'recovered':len(c['recovered_images']),'recovered_objects':len(c['recovered_objects']),'new_FP':len(c['new_FP_images']),'B_FP':o['B']['FP'],'B_FN':o['B']['FN'],'A_ms_mean':p['A']['milliseconds_per_input']['mean'],'B_ms_mean':p['B']['milliseconds_per_input']['mean'],'B_over_A_time':p['B_over_A_walltime'],'runtime_B1_FP':result['runtime'][1]['metrics']['FP'],'runtime_B1_FN':result['runtime'][1]['metrics']['FN']})
write(OUT/'threefold_summary.csv',table)
print('THREEFOLD_ANALYSIS_COMPLETE',json.dumps(table),flush=True)
