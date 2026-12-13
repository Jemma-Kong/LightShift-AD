from pathlib import Path
import numpy as np,pandas as pd,json,subprocess,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'raw/member4_results_all'; S=ROOT/'statistics'; G=ROOT/'figures'; S.mkdir(exist_ok=True);G.mkdir(exist_ok=True)
d=pd.read_csv(P/'held_objects.csv',dtype={'object_id':str}); assert len(d)==60 and d.object_id.nunique()==60
methods=['C','D','F','D_raw','C2','D2','F2']; audits=[]; conflicts=[]; val=[]
for f in range(3):
 p=P/f'fold{f}'; o=pd.read_csv(p/'objects.csv',dtype={'object_id':str}); l=pd.read_csv(p/'per_light.csv',dtype={'object_id':str,'light_id':str}); z=np.load(p/'features.npz'); assert z['embedding'].shape==(600,512) and np.isfinite(z['embedding']).all() and np.isfinite(z['logit']).all(); assert len(l)==600 and l.path.nunique()==600 and l.groupby('object_id').split.nunique().max()==1 and l.groupby('object_id').light_id.nunique().eq(10).all(); assert o.groupby('split').size().to_dict()=={'fit':32,'held':20,'val':8}; assert (l.groupby('object_id').image_label.max().sort_index().values==o.set_index('object_id').object_eval_label.sort_index().values).all(); assert len(o)==60 and o.object_id.nunique()==60; assert np.allclose(l.set_index('path').loc[z['path'],'logit'],z['logit']); cal=json.loads((p/'calibration.json').read_text()); v=o[(o.split=='val')&(o.object_eval_label==0)]; assert len(v)==4
 for m in methods:
  assert np.isclose(v[m].max(),cal['thresholds'][m]); assert ((o[m]>o[m+'_threshold']).astype(int)==o[m+'_alarm']).all(); assert np.allclose(o[m+'_threshold'],cal['thresholds'][m]); r=o.loc[v[m].idxmax()];val.append(dict(fold=f,method=m,threshold=cal['thresholds'][m],normal_val_n=len(v),max_normal_id=r.object_id))
 for _,r in o[o.original_object_labels!=o.object_eval_label].iterrows(): conflicts.append(dict(fold=f,object_id=r.object_id,split=r.split,original=r.original_object_labels,evaluation=r.object_eval_label))
 prov=json.loads((p/'provenance.json').read_text()); audits.append(dict(fold=f,images=len(l),objects=len(o),fit=32,val=8,held=20,lights=10,reference_max=prov['reference_score_check']['max_probability_difference'],reference_limit_pass=prov['reference_score_check']['max_probability_difference']<=.02,checkpoint_sha256=prov['checkpoint_sha256'],manifest_sha256=prov['manifest_sha256']))
pd.DataFrame(audits).to_csv(S/'audit_summary.csv',index=False);pd.DataFrame(conflicts).to_csv(S/'label_conflicts.csv',index=False);pd.DataFrame(val).to_csv(S/'threshold_drivers.csv',index=False)
rows=[];pairs=[];metrics=[]
for scope,g in [(str(f),g) for f,g in d.groupby('fold')]+[('pooled',d)]:
 for m in methods:
  y=g.object_eval_label; a=g[m+'_alarm']; fp=int(((y==0)&(a==1)).sum());fn=int(((y==1)&(a==0)).sum());metrics.append(dict(scope=scope,method=m,n=len(g),positive=int(y.sum()),negative=int((1-y).sum()),FP=fp,FN=fn,TP=int(y.sum())-fn,TN=int((1-y).sum())-fp,mean_encode_ms=g.runtime_ms.mean()))
 for a,b in [('C','D'),('C','F'),('D','F'),('D_raw','D'),('C','C2'),('D','D2'),('F','F2')]:
  for label in [0,1]:
   q=g[g.object_eval_label==label].reset_index(drop=True); ea=q[a+'_alarm'].ne(label).to_numpy(int);eb=q[b+'_alarm'].ne(label).to_numpy(int);delta=eb-ea; n=len(q); rng=np.random.default_rng(42); idx=np.concatenate([rng.choice(v.index.to_numpy(),(10000,len(v)),replace=True) for _,v in q.groupby('fold')],axis=1); ci=np.quantile(delta[idx].mean(1),[.025,.975]); better=int((delta==-1).sum());worse=int((delta==1).sum());rows.append(dict(scope=scope,A=a,B=b,metric='FNR' if label else 'FPR',n=n,error_A=ea.sum(),error_B=eb.sum(),difference=delta.sum(),rate_difference=delta.mean(),ci_low=ci[0],ci_high=ci[1],improved=better,worsened=worse,p=binomtest(better,better+worse).pvalue if better+worse else 1,interpretation='exploratory'))
   if scope=='pooled':
    for i,r in q.iterrows():pairs.append(dict(fold=r.fold,object_id=r.object_id,label=label,A=a,B=b,alarm_A=r[a+'_alarm'],alarm_B=r[b+'_alarm'],error_change=delta[i]))
r=pd.DataFrame(rows);r.to_csv(S/'strategyB_statistics.csv',index=False);pd.DataFrame(pairs).to_csv(S/'strategyB_pairs.csv',index=False);pd.DataFrame(metrics).to_csv(S/'strategyB_metrics_recomputed.csv',index=False)
q=r[(r.scope=='pooled')&r.A.eq('C')&r.B.isin(['D','F'])];print(q.to_string(index=False));fig,ax=plt.subplots(figsize=(8,3.8));y=np.arange(len(q));ax.hlines(y,q.ci_low*100,q.ci_high*100);ax.scatter(q.rate_difference*100,y);ax.axvline(0,ls='--',color='gray');ax.set_yticks(y,[f'{a} to {b}: {m}' for a,b,m in zip(q.A,q.B,q.metric)]);ax.invert_yaxis();ax.set_xlabel('Error-rate difference (percentage points)');ax.set_title('Ring strategy B: paired specimen bootstrap (95% CI)');fig.tight_layout();fig.savefig(G/'strategyB_ci.png',dpi=180);plt.close(fig)
m=pd.DataFrame(metrics);q=m[m.scope=='pooled'];fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(q));ax.bar(x-.18,q.FP,.36,label='FP / 31');ax.bar(x+.18,q.FN,.36,label='FN / 29');ax.set_xticks(x,q.method);ax.set_ylabel('Specimens');ax.legend();ax.set_title('Ring: fixed validation-normal thresholds');fig.tight_layout();fig.savefig(G/'strategyB_errors.png',dpi=180);plt.close(fig)
subprocess.run([sys.executable,str(ROOT/'code/paired_statistics.py'),'--input',str(S/'ring_historical_input.csv'),'--out',str(S/'ring_historical')],check=True)
