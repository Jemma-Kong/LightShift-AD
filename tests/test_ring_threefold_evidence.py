"""Standard-library verification of held-out evidence, without ML dependencies."""
import collections,csv,hashlib,json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'experiments/ring_remaining_gpu_20261207'
REPORT=ROOT/'reports/ring_threefold_20261207'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ranks(values):
    positions={}
    for i,v in enumerate(sorted(values),1):positions.setdefault(v,[]).append(i)
    return [sum(positions[v])/len(positions[v]) for v in values]
def folders(fold):
    root=REPORT/'historical_fold0' if fold==0 else REPORT/f'fold{fold}'
    return root/f'fold{fold}_local',root/f'fold{fold}_timing'

class RingThreefoldEvidenceTests(unittest.TestCase):
    def test_source_bytes_and_specimen_isolation(self):
        pre=load(REPORT/'audit/preflight.json');held=[]
        for name,digest in pre['source_hashes'].items():
            # Audit keys retain their original Windows spelling; resolve the
            # relative key portably without rewriting frozen audit evidence.
            self.assertEqual(hashlib.sha256((CODE/name.replace('\\','/')).read_bytes()).hexdigest(),digest)
        for fold in range(3):
            p=REPORT/'historical_fold0/Ring_fold0.csv' if fold==0 else CODE/f'fold{fold}/Ring_fold{fold}.csv'
            rr=read(p);self.assertEqual(len(rr),600)
            sets={s:{r['object_name'] for r in rr if r['split']==s} for s in ['fit','val','held']}
            self.assertEqual([len(sets[s]) for s in sets],[32,8,20])
            self.assertEqual([sum(r['split']==s for r in rr) for s in sets],[320,80,200])
            self.assertFalse(sets['fit']&sets['val'] or sets['fit']&sets['held'] or sets['val']&sets['held'])
            held.append(sets['held'])
        self.assertEqual(len(set.union(*held)),60)
        self.assertFalse(held[0]&held[1] or held[0]&held[2] or held[1]&held[2])

    def test_600_paired_counts_coverage_and_denominators(self):
        rr=read(REPORT/'analysis/paired_600.csv');data=load(REPORT/'analysis/threefold_results.json')
        self.assertEqual(len({r['img_path'] for r in rr}),600)
        self.assertEqual(collections.Counter(r['image_anomaly'] for r in rr),{'0':310,'1':290})
        for result in data['folds']:
            fold=result['fold'];part=[r for r in rr if int(r['fold'])==fold];o=result['offline'];c=o['changes']
            self.assertEqual(sum(r['review']=='1' for r in part),40)
            self.assertEqual(sum(r['image_anomaly']=='1' and r['initial_alarm']=='0' and r['review']=='1' for r in part),c['selected_initial_misses'])
            for key,field in [('A','initial_alarm'),('B','final_alarm')]:
                self.assertEqual(sum(r['image_anomaly']=='0' and r[field]=='1' for r in part),o[key]['FP'])
                self.assertEqual(sum(r['image_anomaly']=='1' and r[field]=='0' for r in part),o[key]['FN'])
            self.assertEqual({r['img_path'] for r in part if r['image_anomaly']=='1' and r['initial_alarm']=='0' and r['final_alarm']=='1'},set(c['recovered_images']))
            for r in part:
                self.assertFalse(r['initial_alarm']=='1' and r['final_alarm']=='0')
                self.assertFalse(r['initial_alarm']=='1' and r['review']=='1')

    def check_runtime(self,local,timing,summary):
        ref=read(local/'paired_200.csv');cfg=load(timing/'config.json');threshold=load(local/'summary.json')['threshold']
        self.assertEqual(set(cfg),{'paths','fold','image_root','classifier_checkpoint','detector_checkpoint','detector_source','imagenet_weights','crop_head','crop_threshold','reference_input_directory'})
        self.assertEqual(cfg['paths'],[r['img_path'] for r in ref])
        for rep in [1,2,3]:
            for arm in 'AB':
                root=timing/f'{arm}{rep}';pred=load(root/'predictions.json');t=load(root/'timing.json');guard=load(root/'read_guard.json')
                self.assertEqual([p['path'] for p in pred],cfg['paths'])
                self.assertEqual(t['measured_png_opens'],200 if arm=='A' else 240)
                self.assertEqual(t['detector_calls'],0 if arm=='A' else 40)
                self.assertEqual(guard['status'],'complete');self.assertFalse(guard['denied'])
                for p in pred:
                    self.assertEqual(p['initial_alarm'],int(p['initial_score']>p['initial_threshold']))
                    self.assertEqual(p['final_alarm'],int(p['initial_alarm'] or(p['review'] and p['crop_score']>threshold)))
                if arm=='B':
                    released=[p for p in pred if not p['initial_alarm']];sr=ranks([p['initial_score'] for p in released]);dr=ranks([-p['center_brightness'] for p in released])
                    selected={p['path'] for p,_,_ in sorted(zip(released,sr,dr),key=lambda v:(-(.75*v[1]+.25*v[2]),v[0]['path']))[:40]}
                    self.assertEqual(selected,{p['path'] for p in pred if p['review']})
                recorded=next(r for r in summary if r['arm']==arm and r['repeat']==rep)
                self.assertEqual(sum(r['image_anomaly']=='0' and p['final_alarm']==1 for r,p in zip(ref,pred)),recorded['metrics']['FP'])
                self.assertEqual(sum(r['image_anomaly']=='1' and p['final_alarm']==0 for r,p in zip(ref,pred)),recorded['metrics']['FN'])
    def test_all18_plus6_real_inference_records(self):
        data=load(REPORT/'analysis/threefold_results.json')
        for result in data['folds']:
            local,timing=folders(result['fold']);self.check_runtime(local,timing,result['runtime'])
        self.check_runtime(REPORT/'historical_fold0/fold0_local',REPORT/'same_session_fold0/fold0_timing',data['same_session_fold0']['runs'])

    def test_fit_val_guards_and_frozen_historical_models(self):
        final=load(REPORT/'audit/final_verification.json')
        for key in ['original_input_files_unchanged','historical_fold0_outputs_unchanged','historical_original_handoff_zip_unchanged','received_code_and_manifest_bytes_unchanged']:self.assertTrue(final[key])
        for result in final['folds']:
            fold=result['fold'];self.assertEqual(result['detector_frozen_tensors_verified'],105);self.assertEqual(result['optimizer_steps'],1896)
            init=load(REPORT/f'audit/fold{fold}/ring_initial.json');local=load(REPORT/f'audit/fold{fold}/ring_local.json')
            self.assertTrue(init['routing_counterfactual_label_invariance']);self.assertTrue(local['threshold_frozen_before_held'])
            rr=read(CODE/f'fold{fold}/Ring_fold{fold}.csv')
            self.assertEqual(init['train_feature_rows'],[i for i,r in enumerate(rr) if r['split']=='fit'])
            self.assertEqual(init['val_feature_rows'],[i for i,r in enumerate(rr) if r['split']=='val'])
            self.assertEqual(set(local['reads']),{'fit_boxes/mask','train_detector/fit','fit_crop_head/fit','calibrate/val','held_inference/held'})
        supplement=load(REPORT/'audit/same_session_fold0.json')
        self.assertTrue(supplement['no_training_performed']);self.assertTrue(supplement['weights_and_initial_threshold_identical']);self.assertTrue(supplement['historical_outputs_unchanged'])

if __name__=='__main__':unittest.main()
