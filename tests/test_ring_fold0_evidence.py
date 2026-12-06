"""Standard-library checks of the fixed Ring GPU evidence; no model training."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'experiments/ring_fold0_gpu_20261206'
REPORT=ROOT/'reports/ring_fold0_gpu_20261206'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ranks(values):
    result={}
    for i,v in enumerate(sorted(values),1):result.setdefault(v,[]).append(i)
    return [sum(result[v])/len(result[v]) for v in values]

class RingEvidenceTests(unittest.TestCase):
    def test_specimen_split_and_original_source(self):
        rr=rows(CODE/'Ring_fold0.csv')
        self.assertEqual(len({r['img_path'] for r in rr}),600)
        groups={s:{r['object_name'] for r in rr if r['split']==s} for s in ['fit','val','held']}
        self.assertEqual([len(groups[s]) for s in groups],[32,8,20])
        for a,b in [('fit','val'),('fit','held'),('val','held')]:self.assertFalse(groups[a]&groups[b])
        self.assertEqual([sum(r['split']==s for r in rr) for s in groups],[320,80,200])
        audit=load(REPORT/'audit/preflight.json')
        self.assertFalse(audit['cross_split_byte_or_pixel_duplicates'])
        for name,data in audit['source_matches'].items():
            self.assertEqual(hashlib.sha256((CODE/name).read_bytes()).hexdigest(),data['sha256'],name)

    def test_no_recovery_and_one_additional_false_alarm(self):
        rr=rows(REPORT/'fold0_local/paired_200.csv')
        self.assertEqual(len(rr),200)
        self.assertEqual(sum(r['image_anomaly']=='1' for r in rr),100)
        for field,expected in [('initial_alarm',(49,10)),('final_alarm',(50,10))]:
            self.assertEqual((sum(r['image_anomaly']=='0' and r[field]=='1' for r in rr),sum(r['image_anomaly']=='1' and r[field]=='0' for r in rr)),expected)
        misses=[r for r in rr if r['image_anomaly']=='1' and r['initial_alarm']=='0']
        self.assertEqual({r['object_name'] for r in misses},{'scratch_1_026'})
        self.assertEqual(sum(r['review']=='1' for r in misses),2)
        self.assertFalse(any(r['final_alarm']=='1' for r in misses))
        extra=[r['img_path'] for r in rr if r['image_anomaly']=='0' and r['initial_alarm']=='0' and r['final_alarm']=='1']
        self.assertEqual(extra,['Ring/Good/024/A000_I07.png'])

    def test_runtime_predictions_budget_ranking_and_decisions(self):
        reference=rows(REPORT/'fold0_local/paired_200.csv')
        cfg=load(REPORT/'fold0_timing/config.json')
        self.assertEqual(set(cfg),{'paths','fold','image_root','classifier_checkpoint','detector_checkpoint','detector_source','imagenet_weights','crop_head','crop_threshold','reference_input_directory'})
        self.assertEqual(cfg['paths'],[r['img_path'] for r in reference])
        threshold=load(REPORT/'fold0_local/summary.json')['threshold']
        for rep in range(1,4):
            for arm in 'AB':
                folder=REPORT/f'fold0_timing/{arm}{rep}'
                pred=load(folder/'predictions.json');timing=load(folder/'timing.json');guard=load(folder/'read_guard.json')
                self.assertEqual([r['path'] for r in pred],cfg['paths'])
                self.assertEqual(timing['measured_png_opens'],200 if arm=='A' else 240)
                self.assertEqual(timing['detector_calls'],0 if arm=='A' else 40)
                self.assertEqual(timing['crop_encoder_calls'],0 if arm=='A' else 40)
                self.assertEqual(guard['status'],'complete');self.assertFalse(guard['denied'])
                for r,ref in zip(pred,reference):
                    self.assertEqual(r['initial_alarm'],int(r['initial_score']>r['initial_threshold']))
                    expected=int(r['initial_alarm'] or (r['review'] and r['crop_score']>threshold))
                    self.assertEqual(r['final_alarm'],expected)
                    self.assertEqual(r['final_alarm'],int(ref['initial_alarm' if arm=='A' else 'final_alarm']))
                if arm=='B':
                    released=[r for r in pred if not r['initial_alarm']]
                    sr=ranks([r['initial_score'] for r in released]);dr=ranks([-r['center_brightness'] for r in released])
                    ordered=sorted(zip(released,sr,dr),key=lambda x:(-(.75*x[1]+.25*x[2]),x[0]['path']))
                    self.assertEqual({r['path'] for r in pred if r['review']},{r['path'] for r,_,_ in ordered[:40]})

    def test_fit_only_training_and_frozen_model_verification(self):
        audit=load(REPORT/'audit/training_audit.json')
        self.assertEqual(audit['status'],'complete')
        self.assertEqual(audit['optimizer_steps'],1908)
        self.assertEqual(audit['training_images_unique'],317)
        self.assertEqual(audit['training_image_visits'],3804)
        self.assertEqual(set(audit['image_reads']),{'fit_boxes/mask','train_detector/fit','fit_crop_head/fit','calibrate/val','held_inference/held'})
        self.assertTrue(audit['threshold_frozen_before_held'])
        self.assertFalse(audit['original_input_files_changed'])
        final=load(REPORT/'audit/final_model_verification.json')
        self.assertEqual(final['tensors_checked'],105);self.assertFalse(final['mismatches'])
        self.assertTrue(final['frozen_backbone_and_all_BN_buffers_equal_to_imagenet'])

if __name__=='__main__':unittest.main()
