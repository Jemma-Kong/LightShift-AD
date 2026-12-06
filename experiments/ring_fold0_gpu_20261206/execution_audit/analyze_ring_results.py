"""Independent paired assessment; never feeds results back into training."""
from pathlib import Path
import collections,csv,hashlib,json,statistics

BASE=Path(__file__).resolve().parent;S=BASE/'ring_fold0_20261206'
root=Path(json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))['root'])
out=S/'analysis';out.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ref=read(root/'fold0_local/paired_200.csv');assert len(ref)==200
truth=[int(r['image_anomaly']) for r in ref]
assert sum(truth)==100 and len(truth)-sum(truth)==100
def metrics(pred):
    tp=sum(a and b for a,b in zip(pred,truth));fp=sum(a and not b for a,b in zip(pred,truth));fn=sum(not a and b for a,b in zip(pred,truth));tn=200-tp-fp-fn
    return dict(N=200,normal=100,defect=100,TP=tp,FP=fp,FN=fn,TN=tn,FPR=fp/100,FNR=fn/100,recall=tp/100,precision=tp/(tp+fp),accuracy=(tp+tn)/200,balanced_accuracy=(tp+tn)/200)
def transitions(initial,final,selected):
    assert all(not a or b for a,b in zip(initial,final)), 'Initial alarms cancelled'
    missed=[i for i,(a,y) in enumerate(zip(initial,truth)) if not a and y]
    recover=[ref[i] for i in missed if final[i]]
    extra=[ref[i] for i,(a,b,y) in enumerate(zip(initial,final,truth)) if not a and b and not y]
    return {'selected':sum(selected),'initial_missed':len(missed),'selected_initial_misses':sum(selected[i] for i in missed),'best_possible_final_FN':len(missed)-sum(selected[i] for i in missed),'recovered_images':[r['img_path'] for r in recover],'recovered_objects':sorted({r['object_name'] for r in recover}),'new_FP_images':[r['img_path'] for r in extra],'new_FP_objects':sorted({r['object_name'] for r in extra})}
cpuA=[int(r['initial_alarm']) for r in ref];cpuB=[int(r['final_alarm']) for r in ref];cpuSel=[int(r['review']) for r in ref]
offline={'A':metrics(cpuA),'B':metrics(cpuB),'changes':transitions(cpuA,cpuB,cpuSel),'crop_threshold':load(root/'fold0_local/summary.json')['threshold']}
timings=[];preds={};runtime=[]
for rep in range(1,4):
    for arm in 'AB':
        folder=root/f'fold0_timing/{arm}{rep}'
        p=load(folder/'predictions.json');t=load(folder/'timing.json');guard=load(folder/'read_guard.json')
        assert guard['status']=='complete' and not guard['denied']
        assert [r['img_path'] for r in ref]==[r['path'] for r in p]
        assert t['measured_png_opens']==(200 if arm=='A' else 240)
        assert t['detector_calls']==(0 if arm=='A' else 40)
        preds[arm,rep]=p;timings.append(t)
        actual=[r['final_alarm'] for r in p];initial=[r['initial_alarm'] for r in p];sel=[r['review'] for r in p]
        comparison={'arm':arm,'repeat':rep,'metrics':metrics(actual),'offline_final_decision_differences':sum(a!=b for a,b in zip(actual,cpuA if arm=='A' else cpuB)),'offline_initial_decision_differences':sum(a!=b for a,b in zip(initial,cpuA)),'offline_initial_score_max_abs_delta':max(abs(r['initial_score']-float(s['initial_score'])) for r,s in zip(p,ref))}
        if arm=='B':
            comparison['changes']=transitions(initial,actual,sel)
            comparison['routing_symmetric_difference']=sum(a!=b for a,b in zip(sel,cpuSel))
            comparison['crop_score_max_abs_delta_shared_selected']=max([abs(r['crop_score']-float(s['crop_score'])) for r,s in zip(p,ref) if r['review'] and s['review']=='1'] or [0])
        runtime.append(comparison)
def summarize(vals):return {'mean':statistics.mean(vals),'sample_sd':statistics.stdev(vals),'min':min(vals),'max':max(vals)}
perf={}
for arm in 'AB':
    tt=[t for t in timings if t['path']==arm]
    perf[arm]={k:summarize([t[k] for t in tt]) for k in ['milliseconds_per_input','batch_seconds','throughput_images_per_second','peak_allocated_bytes','peak_reserved_bytes','initial_compute_p95_ms','per_image_total_compute_p95_ms','batch_release_final_ready_p95_ms','initial_png_read_decode_ms','initial_preprocess_transfer_infer_score_ms','brightness_ms','batch_sort_ms','review_png_reread_decode_ms','review_detector_ms','review_crop_low_ms','cuda_context_init_seconds','warmup_seconds']}
    perf[arm]['repeated200_decisions_identical']=all([r['final_alarm'] for r in preds[arm,1]]==[r['final_alarm'] for r in preds[arm,i]] for i in [2,3])
    perf[arm]['model_loading_seconds']=[t['model_loading'] for t in tt]
    perf[arm]['crop_encoder_calls']=[t['crop_encoder_calls'] for t in tt]
perf['B_over_A_walltime_ratio']=perf['B']['milliseconds_per_input']['mean']/perf['A']['milliseconds_per_input']['mean']
cases=[]
for i,r in enumerate(ref):
    row={k:r[k] for k in ['img_path','object_name','illumination','image_anomaly','detectable']}
    row.update(offline_initial_score=r['initial_score'],offline_initial_alarm=cpuA[i],offline_review=cpuSel[i],offline_crop_score=r['crop_score'],offline_final_alarm=cpuB[i])
    for arm in 'AB':
        for rep in range(1,4):
            p=preds[arm,rep][i]
            for key in ['initial_score','initial_alarm','review','crop_score','final_alarm']:
                row[f'{arm}{rep}_{key}']=p[key]
    cases.append(row)
write(out/'paired_offline_and_gpu_200.csv',cases)
objects=[]
for obj in sorted({r['object_name'] for r in ref}):
    ids=[i for i,r in enumerate(ref) if r['object_name']==obj]
    objrow={'object_name':obj,'images':len(ids),'defect_images':sum(truth[i] for i in ids)}
    for arm,pp in [('offline_A',cpuA),('offline_B',cpuB),('GPU_A1',[r['final_alarm'] for r in preds['A',1]]),('GPU_B1',[r['final_alarm'] for r in preds['B',1]])]:
        objrow[arm+'_FN']=sum(truth[i] and not pp[i] for i in ids)
        objrow[arm+'_FP']=sum(not truth[i] and pp[i] for i in ids)
    objects.append(objrow)
write(out/'by_object.csv',objects)
by_light=[]
for light in sorted({r['illumination'] for r in ref}):
    ids=[i for i,r in enumerate(ref) if r['illumination']==light]
    item={'illumination':light,'images':len(ids),'normal':sum(not truth[i] for i in ids),'defect':sum(truth[i] for i in ids)}
    for arm,pp in [('offline_A',cpuA),('offline_B',cpuB),('GPU_A1',[r['final_alarm'] for r in preds['A',1]]),('GPU_B1',[r['final_alarm'] for r in preds['B',1]])]:
        item[arm+'_FP']=sum(not truth[i] and pp[i] for i in ids)
        item[arm+'_FN']=sum(truth[i] and not pp[i] for i in ids)
    by_light.append(item)
write(out/'by_illumination.csv',by_light)
result={'offline':offline,'runtime':runtime,'performance':perf,'unique_held_images':200,'unique_held_objects':20,'timing_repeats_per_arm':3,'caveat':'Three timing repetitions reuse the same200 images. Offline CPU initial and GPU runtime actual decisions remain separate. One fixed development fold; trained Ring-specific models, no zero-shot Motor weight transfer.'}
save(out/'results.json',result)
flat=[dict(evaluation='offline_'+arm,**offline[arm]) for arm in 'AB']+[dict(evaluation=f"GPU_{r['arm']}{r['repeat']}",**r['metrics']) for r in runtime]
write(out/'metrics.csv',flat)
train=load(S/'audit/training_audit.json');loss_rows=[]
for i,loss in enumerate(train['losses']):
    loss_rows.append({'step':i+1,'epoch':i//159+1,'total_loss':sum(loss.values()),**loss})
write(out/'training_loss_by_step.csv',loss_rows)
epoch_rows=[]
for epoch in range(1,13):
    rr=[r for r in loss_rows if r['epoch']==epoch]
    epoch_rows.append({'epoch':epoch,'steps':len(rr),**{k:statistics.mean(r[k] for r in rr) for k in ['total_loss','loss_classifier','loss_box_reg','loss_objectness','loss_rpn_box_reg']}})
write(out/'training_loss_by_epoch.csv',epoch_rows)
verification={'all_6_read_guards_passed':True,'all_6_expected_png_and_detector_counts_passed':True,'alarms_never_cancelled':True,'source_summary_recomputed':all(offline[arm][k]==load(root/'fold0_local/summary.json')[key][k] for arm,key in [('A','initial_alarm'),('B','final_alarm')] for k in ['FP','FN']),'input_files_unchanged':not load(S/'audit/training_audit.json')['original_input_files_changed']}
save(out/'independent_verification.json',verification)
assert all(verification.values()),verification
print(json.dumps({'offline':offline,'runtime':runtime,'performance_brief':{a:{'ms':perf[a]['milliseconds_per_input'],'peak_allocated_MiB':perf[a]['peak_allocated_bytes']['mean']/2**20} for a in 'AB'}},ensure_ascii=False,indent=2),flush=True)
