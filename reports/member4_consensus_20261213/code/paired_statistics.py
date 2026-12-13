import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--input',default='final_predictions.csv')
p.add_argument('--out',default='paired_results')
p.add_argument('--object-col',default='object')
p.add_argument('--truth',default='truth')
p.add_argument('--a',default='one')
p.add_argument('--b',default='three')
p.add_argument('--object-only',action='store_true')
a=p.parse_args(); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.input,dtype={a.object_col:str}); cols=[a.truth,a.a,a.b]
assert not d[['fold',a.object_col]+cols].isna().any().any()
assert all(d[c].isin([0,1]).all() for c in cols)
assert d.groupby(a.object_col).fold.nunique().max()==1
if 'path' in d: assert not d.duplicated(['fold','path']).any()
rows=[]
for (f,o),g in d.groupby(['fold',a.object_col]):
 y,x,z=[g[c].to_numpy(dtype=int) for c in cols]; t=int(y.max()); A=int(x.max());B=int(z.max())
 if a.object_only: assert len(g)==1
 rows.append(dict(fold=f,object_id=o,label=t,A=A,B=B,n=len(y),positive=y.sum(),negative=(1-y).sum(),fn_A=((y==1)&(x==0)).sum(),fn_B=((y==1)&(z==0)).sum(),fp_A=((y==0)&(x==1)).sum(),fp_B=((y==0)&(z==1)).sum(),recovered_images=((y==1)&(x==0)&(z==1)).sum(),new_missed_images=((y==1)&(x==1)&(z==0)).sum(),recovered_object=int(t==1 and A==0 and B==1),new_missed_object=int(t==1 and A==1 and B==0)))
r=pd.DataFrame(rows);r.to_csv(out/'paired_objects.csv',index=False)
results=[]
for scope,g in [(str(f),g) for f,g in r.groupby('fold')]+[('pooled',r)]:
 rng=np.random.default_rng(42);g=g.reset_index(drop=True)
 idx=np.concatenate([rng.choice(v.index.to_numpy(),size=(10000,len(v)),replace=True) for _,v in g.groupby(['fold','label'])],axis=1)
 for label in [1,0]:
  sub=g[g.label==label]; n=len(sub)
  if not n: continue
  ea=(g.label.eq(label)&g.A.ne(label)).to_numpy(int);eb=(g.label.eq(label)&g.B.ne(label)).to_numpy(int)
  delta=eb-ea; den=(g.label==label).to_numpy(int); vals=delta[idx].sum(1)/den[idx].sum(1)
  better=int(((ea==1)&(eb==0)).sum());worse=int(((ea==0)&(eb==1)).sum())
  results.append(dict(scope=scope,metric='object_FNR' if label else 'object_FPR',denominator=n,A=int(ea.sum()),B=int(eb.sum()),difference=int(delta.sum()),rate_difference=delta.sum()/n,ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),improved=better,worsened=worse,p=binomtest(better,better+worse,.5).pvalue if better+worse else 1, test='exact_McNemar'))
 if not a.object_only:
  for err,denom in [('fn','positive'),('fp','negative')]:
   aa=g[err+'_A'].to_numpy();bb=g[err+'_B'].to_numpy();dd=bb-aa;den=g[denom].to_numpy();n=den.sum()
   if not n:continue
   ds=den[idx].sum(1);valid=ds>0; vals=dd[idx].sum(1)[valid]/ds[valid]
   signs=rng.choice([-1,1],size=(100000,len(g)));pv=(1+np.sum(np.abs(signs@dd)>=abs(dd.sum())))/100001
   results.append(dict(scope=scope,metric='image_'+err.upper()+'R',denominator=n,A=aa.sum(),B=bb.sum(),difference=dd.sum(),rate_difference=dd.sum()/n,ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),improved='',worsened='',p=pv,test='cluster_permutation_MC_100000'))
res=pd.DataFrame(results);res['interpretation']='exploratory; conditional on fixed folds/models';res.to_csv(out/'statistics.csv',index=False)
q=res[res.scope=='pooled'];fig,ax=plt.subplots(figsize=(7,3.7));v=q.rate_difference.to_numpy()*100;lo=q.ci_low.to_numpy()*100;hi=q.ci_high.to_numpy()*100;y=np.arange(len(q));ax.hlines(y,lo,hi);ax.scatter(v,y);ax.axvline(0,ls='--',color='gray');ax.set_yticks(y,q.metric);ax.invert_yaxis();ax.set_xlabel('B minus A error rate (percentage points)');ax.set_title('Paired specimen bootstrap: 95% intervals');fig.tight_layout();fig.savefig(out/'paired_ci.png',dpi=180);plt.close(fig)
print(q.to_string(index=False));print('Recovered images:',r.recovered_images.sum(),'objects involved:',(r.recovered_images>0).sum());print('New missed images:',r.new_missed_images.sum(),'objects involved:',(r.new_missed_images>0).sum());print(r[(r.recovered_object==1)|(r.new_missed_object==1)].to_string(index=False))
