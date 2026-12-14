"""Verify the four unmodified archives. Pass --cache for independent pixel AP checks."""
from pathlib import Path
import argparse, csv, hashlib, io, json, math, statistics
from collections import Counter
from zipfile import ZipFile
import cv2
import numpy as np

ARMS = {'ours10':12193, 'unet1':7767937, 'unet10':7767937, 'deeplab10':40400353}
SEEDS = [17,29,43]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(folder, cache):
    cv2.setNumThreads(1)
    sums = {line.split('  ')[1]:line.split('  ')[0] for line in
            (folder/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()}
    check(set(sums) == {'ring_results.zip'} | {f'f{i}_weights_maps.zip' for i in range(3)}, 'Expected 4 archives')
    audit = dict(archives={}, independent_pixel_AP_checks=0, timed_forwards=0, prediction_records=0, specimen_rows=0)
    for name,expected in sums.items():
        path = folder/name
        check(sha(path)==expected, name+' SHA256')
        with ZipFile(path) as z:
            check(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),name+' CRC or duplicates')
            audit['archives'][name] = dict(bytes=path.stat().st_size, sha256=expected, entries=len(z.namelist()))
    with ZipFile(folder/'ring_results.zip') as z:
        def get(name):
            return json.loads(z.read(name).decode('utf-8-sig'))
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
        lock = get('lock.json')
        check(lock['runtime']['device']=='cuda' and lock['runtime']['precision']=='FP32' and
              lock['batch']==12 and lock['side']==256 and lock['steps']==300 and lock['seeds']==SEEDS,'Protocol')
        check(get('completed.json')['models']==36 and get('completed.json')['steps_per_model']==300,'Completion')
        check(set(lock['arms'])==set(ARMS), 'Methods')
        folds=get('source/meta/folds.json')
        check(folds == lock['folds'], 'Fold metadata')
        plans=get('source/meta/plans.json')
        items={r['oid']:r for r in get('source/meta/items.json')}
        dev={i for i,r in items.items() if r['split']=='dev'}
        val={i for i,r in items.items() if r['split']=='validation'}
        check(len(items)==80 and len(dev)==60 and len(val)==20 and not dev&val,'Roles')
        check(Counter(i for f in folds for i in f['held_objects'])==Counter(dev),'Unique dev coverage')
        check(len({p for r in items.values() for p in r['images']})==800,'Images')
        check(hashlib.sha256(z.read('source/INPUT_SHA256.txt')).hexdigest()==lock['inputs']['manifest_sha256'],'Input manifest')
        for line in z.read('source/INPUT_SHA256.txt').decode('utf-8-sig').splitlines():
            h,p=line.split('  ',1)
            if p.endswith('.py') or p.startswith('meta/'):
                check(hashlib.sha256(z.read('source/'+p)).hexdigest()==h, p)
        train=[]
        maps={}
        for f,fold in enumerate(folds):
            fit,cal,held=[set(fold[k+'_objects']) for k in ('fit','val','held')]
            check((len(fit),len(cal),len(held))==(32,8,20) and fit|cal|held==dev, f'Fold {f} isolation')
            with ZipFile(folder/f'f{f}_weights_maps.zip') as archive:
                expected_weights={f'models/{a}/f{f}_s{s}.pt' for a in ARMS for s in SEEDS}
                expected_maps={f'maps/{a}/f{f}_{oid}.npy' for a in ARMS for oid in held|val}
                check(set(archive.namelist())==expected_maps|expected_weights, f'Fold {f} payload')
                for arm in ARMS:
                    for seed in SEEDS:
                        base=f'models/{arm}/f{f}_s{seed}'
                        rec=get(base+'.json')
                        check(rec['arm']==arm and rec['fold']==f and rec['seed']==seed and rec['fit']==fold['fit_objects'],base)
                        check(rec['parameters']==ARMS[arm] and rec['batch']==12 and rec['steps']==300,base)
                        check(rec['plan_sha256']==plans[f'f{f}_s{seed}'],base+' sampling')
                        check([r['step'] for r in rec['history']]==[1,50,100,150,200,250,300],base+' log coverage')
                        check(all(math.isfinite(v) for r in rec['history'] for v in r.values()),base+' nonfinite')
                        with archive.open(base+'.pt') as stream:
                            check(hashlib.file_digest(stream,'sha256').hexdigest()==rec['sha256'],base+' state')
                        train.append(dict(arm=arm,fold=f,seed=seed,steps=300,seconds=rec['history'][-1]['elapsed_s'],
                                          last_loss=rec['history'][-1]['loss'],peak_mib=rec['train_peak_mib']))
                    for oid in held|val:
                        data=np.load(io.BytesIO(archive.read(f'maps/{arm}/f{f}_{oid}.npy')),allow_pickle=False)
                        check(data.dtype==np.float16 and data.shape==(512,512) and np.isfinite(data).all(),(arm,f,oid))
                        if items[oid]['y'] and cache is not None:
                            maps.setdefault((arm,oid),[]).append(data)
        summary=table('summary.csv')
        check(len(summary)==8 and len(table('paired.csv'))==8 and len(table('paired_by_object.csv'))==320,'Summary coverage')
        audit.update(models=len(train), training_steps=sum(r['steps'] for r in train),
                     training_seconds=sum(r['seconds'] for r in train), maps=480,
                     runtime=lock['runtime'], main_results=summary, pairs=table('paired.csv'))
        for arm in ARMS:
            rows=table(f'analysis/{arm}/specimens.csv')
            check(len(rows)==80 and {r['oid'] for r in rows}==set(items),arm+' specimen coverage')
            audit['specimen_rows']+=len(rows)
            timings=table('timings/'+arm+'.csv')
            check(len(timings)==120 and all(float(r['forward_ms'])>0 for r in timings),arm+' timing')
            check({(int(r['fold']),int(r['repeat'])) for r in timings}=={(f,j) for f in range(3) for j in range(40)},arm)
            audit['timed_forwards']+=len(timings)
            votes=Counter()
            for f,part in enumerate(folds):
                pred=get(f'predictions/{arm}/fold{f}.json')
                audit['prediction_records']+=len(pred)
                check(len(pred)==192 and all(math.isfinite(r['score']) for r in pred),arm+' prediction records')
                for seed in ('17','29','43','ensemble'):
                    subset=[r for r in pred if r['seed']==seed]
                    check(len(subset)==48,arm+' seed coverage')
                    for role,expected in [('cal',part['val_objects']),('dev',part['held_objects']),('validation',val)]:
                        check({r['oid'] for r in subset if r['split']==role}==set(expected),(arm,f,seed,role))
                    if seed=='ensemble':
                        normal=[r['score'] for r in subset if r['split']=='cal' and not items[r['oid']]['y']]
                        check(len(normal)==4,arm+' normal calibration')
                        for r in subset:
                            if r['split']!='cal':
                                votes[r['oid']]+=int(r['score']>max(normal))
            for r in rows:
                oid=r['oid']
                check(int(r['alarm'])==int(votes[oid]>int(oid in val)) and int(r['votes'])==votes[oid],(arm,oid,'vote'))
                check(int(r['label'])==items[oid]['y'] and r['split']==items[oid]['split'],(arm,oid,'label'))
                if int(r['label']) and cache is not None:
                    with np.load(cache/(oid+'_gt.npz'),allow_pickle=False) as gtfile:
                        gt=gtfile['mask']
                    check(hashlib.sha256(gt.tobytes()).hexdigest()==items[oid]['mask_sha256'],'Mask '+oid)
                    heat=cv2.resize(np.mean(np.stack(maps[arm,oid]).astype('float32'),axis=0),(1024,1024),interpolation=cv2.INTER_LINEAR)
                    # Independently compute precision at each distinct positive score, with ties grouped.
                    sorted_heat=np.sort(heat.ravel())
                    levels,counts=np.unique(heat[gt.astype(bool)],return_counts=True)
                    n_retrieved=sorted_heat.size-np.searchsorted(sorted_heat,levels,side='left')
                    positive_ranks=np.cumsum(counts[::-1])[::-1]
                    ap=float(np.average(positive_ranks/n_retrieved,weights=counts))
                    check(abs(float(r['pixel_AP'])-ap)<1e-10,(arm,oid,'pixel AP',ap,r['pixel_AP']))
                    audit['independent_pixel_AP_checks']+=1
            for split,role in [('dev',dev),('validation',val)]:
                sub=[r for r in rows if r['split']==split]
                sr,=[r for r in summary if r['arm']==arm and r['split']==split]
                fp=sum(r['label']=='0' and r['alarm']=='1' for r in sub)
                fn=sum(r['label']=='1' and r['alarm']=='0' for r in sub)
                localized=sum(int(r['alarm']) and int(r['matched'])>0 for r in sub)
                aps=[float(r['pixel_AP']) for r in sub if int(r['label'])]
                check(len(aps)==(29 if split=='dev' else 9) and len(sub)==len(role),'AP denominator')
                check(abs(statistics.mean(aps)-float(sr['positive_macro_AP']))<1e-12,arm+' macro AP')
                check((fp,fn,localized,sum(int(r['matched']) for r in sub))==tuple(int(sr[k]) for k in ('fp','fn','alarmed_localized','matched')),arm+' counts')
                check(abs(statistics.median(float(r['forward_ms']) for r in timings)-float(sr['forward_ms_median']))<1e-8,'Timing')
        audit['status']='passed'
        audit['training']=train
        return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--cache',type=Path,help='Full release cache directory for independent pixel AP verification')
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    result=verify(args.folder,args.cache)
    if args.save:
        args.save.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print({k:v for k,v in result.items() if k not in ('training','runtime','main_results','pairs')})
