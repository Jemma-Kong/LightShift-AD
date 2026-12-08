"""Stdlib audit of fixed capacity, thresholds, paired errors and role isolation."""
import collections,csv,hashlib,json,math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1];CODE=ROOT/'experiments/motor_random_experts_20261208';REPORT=ROOT/'reports/motor_random_experts_20261208'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def auc(labels,scores):
    positions={}
    for i,v in enumerate(sorted(scores),1):positions.setdefault(v,[]).append(i)
    ranks={k:sum(v)/len(v) for k,v in positions.items()};pos=sum(labels);neg=len(labels)-pos
    return (sum(ranks[s] for y,s in zip(labels,scores) if y)-pos*(pos+1)/2)/(pos*neg)

class MotorRandomEvidenceTests(unittest.TestCase):
    def test_original_bytes_roles_and_equal_capacity(self):
        pre=load(REPORT/'audit/preflight.json')
        for name,digest in pre['input_source_hashes'].items():self.assertEqual(hashlib.sha256((CODE/'packet'/name.replace('\\','/')).read_bytes()).hexdigest(),digest)
        rr=read(CODE/'packet/manifest_1000.csv');groups=read(REPORT/'analysis/group_assignments_1000.csv')
        self.assertEqual([r['img_path'] for r in rr],[r['img_path'] for r in groups]);self.assertEqual(len(rr),1000)
        objects={s:{r['object_name'] for r in rr if r['role']==s} for s in ['train','validation','test']}
        self.assertEqual([len(v) for v in objects.values()],[60,20,20])
        self.assertFalse(objects['train']&objects['validation'] or objects['train']&objects['test'] or objects['validation']&objects['test'])
        for obj in set.union(*objects.values()):
            part=[r for r in groups if r['object_name']==obj]
            for field in ['CAE_group','random_17_group','random_29_group','random_43_group']:self.assertEqual(collections.Counter(r[field] for r in part),{'0':8,'1':2})
        for role in objects:
            for seed in [17,29,43]:
                expected=collections.Counter((r['CAE_group'],r['image_anomaly']) for r in groups if r['role']==role)
                actual=collections.Counter((r[f'random_{seed}_group'],r['image_anomaly']) for r in groups if r['role']==role)
                self.assertEqual(actual,expected)
        self.assertEqual(pre['cache_sha256'],'aedf7b680df84e882d22995f3ff66870d588813d78283510356b2a581e1450e7')

    def test_all_five_metrics_independently(self):
        rr=read(REPORT/'analysis/paired_test_200.csv');metrics=read(REPORT/'analysis/comparison_metrics.csv')
        self.assertEqual(len(rr),200);self.assertEqual(len({r['object_name'] for r in rr}),20)
        y=[int(r['image_anomaly']) for r in rr];self.assertEqual(sum(y),100)
        for item in metrics:
            model=item['model'];pred=[int(r[model+'_predicted']) for r in rr];scores=[float(r[model+'_score']) for r in rr];threshold=float(item['threshold'])
            self.assertEqual(pred,[int(s>threshold) for s in scores])
            fp=sum(not a and b for a,b in zip(y,pred));fn=sum(a and not b for a,b in zip(y,pred))
            self.assertEqual((fp,fn),(int(item['fp']),int(item['fn'])))
            self.assertAlmostEqual(auc(y,scores),float(item['auroc']),places=12)
            self.assertAlmostEqual(((100-fn)+(100-fp))/200,float(item['balanced_accuracy']),places=12)
        self.assertEqual({r['model']:(int(r['fp']),int(r['fn'])) for r in metrics},{'global':(5,5),'CAE_KMeans_k2':(6,7),'random_17':(3,9),'random_29':(7,4),'random_43':(8,9)})

    def test_fit_rows_warm_start_and_threshold_before_test(self):
        audit=load(REPORT/'audit/execution.json');rows=read(CODE/'packet/manifest_1000.csv');routes=read(CODE/'packet/routes.csv')
        self.assertEqual(audit['status'],'complete');self.assertFalse(audit['original_files_changed']);self.assertFalse(audit['input_source_changed'])
        self.assertEqual(len(audit['heads']),6);self.assertEqual(audit['optimizer_steps'],862)
        for head in audit['heads']:
            seed=head['seed'];group=head['group'];ck=head['checkpoint_metadata'];mapping={r['img_path']:int(r['group']) for r in routes if int(r['seed'])==seed}
            tr=[i for i,r in enumerate(rows) if r['role']=='train' and mapping[r['img_path']]==group];va=[i for i,r in enumerate(rows) if r['role']=='validation' and mapping[r['img_path']]==group]
            self.assertEqual(ck['train_rows'],tr);self.assertEqual(ck['validation_rows'],va)
            self.assertEqual(head['initial_tensor_sha256'],audit['global_initial_tensor_sha256']);self.assertTrue(head['BN_buffers_equal_global'])
            self.assertEqual(head['optimizer_steps'],math.ceil(len(tr)/16)*ck['epochs_run'])
            self.assertEqual(audit['feature_reads'][f'{seed}/{group}/train'],len(tr)*ck['epochs_run'])
            self.assertEqual(audit['feature_reads'][f'{seed}/{group}/validation'],len(va)*(ck['epochs_run']+1))
        events=[json.loads(line) for line in (REPORT/'audit/events.jsonl').read_text(encoding='utf-8').splitlines()];locked=set()
        for event in events:
            if event['event']=='threshold_frozen':locked.add(event['seed'])
            if event['event']=='postfit_prediction' and event['role']=='test':self.assertIn(event['seed'],locked)
        self.assertEqual(locked,{17,29,43})

    def test_specimen_paired_changes(self):
        rr=read(REPORT/'analysis/paired_test_200.csv')
        for item in read(REPORT/'analysis/paired_changes.csv'):
            baseline=item['baseline'];name='random_'+item['random_seed'];kind=item['change'];expected=[]
            for r in rr:
                y=int(r['image_anomaly']);a=int(r[baseline+'_predicted']);b=int(r[name+'_predicted'])
                match={'new_FP':not y and not a and b,'removed_FP':not y and a and not b,'new_FN':y and a and not b,'recovered_FN':y and not a and b}[kind]
                if match:expected.append(r)
            self.assertEqual(len(expected),int(item['images']));self.assertEqual(len({r['object_name'] for r in expected}),int(item['objects']))
            self.assertEqual([r['img_path'] for r in expected],item['image_paths'].split('|') if item['image_paths'] else [])

if __name__=='__main__':unittest.main()
