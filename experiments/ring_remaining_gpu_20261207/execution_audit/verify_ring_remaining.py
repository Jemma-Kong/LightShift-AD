"""Verify all original data/source bytes and new independent model checkpoints."""
from pathlib import Path
import hashlib,json,zipfile
import torch
from torchvision.models import resnet18

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
pre=load(S/'audit/preflight.json');base=Path(pre['base'])
for name,digest in pre['original_files_frozen'].items():assert sha(base/name)==digest,name
old=load(BASE/'ring_fold0_20261206/audit/final_model_verification.json')
for name,digest in old['new_artifact_hashes'].items():assert sha(base/name)==digest,name
original_zip=BASE/'交接文件夹_20261206_Ring第一折_局部复查与GPU测速.zip'
assert sha(original_zip)=='1c153ab7e78a5139c3234803e9d97b22cc1215b865deb7887c5cae4ae2e1d752'
with zipfile.ZipFile(S/'ring_folds1_2_gpu.zip') as z:
    for name in z.namelist():
        if not name.endswith('/'):assert (S/'run'/name).read_bytes()==z.read(name),name
reference=resnet18(weights=None)
reference.load_state_dict(torch.load(base/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True));reference=reference.state_dict()
results=[]
for fold in [1,2]:
    root=S/f'run/fold{fold}';a=S/f'audit/fold{fold}'
    for stage in ['ring_initial','ring_local','time_ring']:
        state=load(a/f'{stage}.json');assert state['status']=='complete' and not state['source_files_changed']
    init=load(a/'ring_initial.json');local=load(a/'ring_local.json')
    assert init['routing_counterfactual_label_invariance']
    assert init['steps']==20*init['checkpoint_metadata']['epochs_run']
    assert local['threshold_frozen_before_held']
    assert local['steps']==1896 and len(local['samples'])==3780
    assert set(local['reads'])=={'fit_boxes/mask','train_detector/fit','fit_crop_head/fit','calibrate/val','held_inference/held'}
    head=torch.load(root/f'fold{fold}_initial/training/head.pt',map_location='cpu',weights_only=True)
    full=torch.load(root/f'fold{fold}_timing/classifier.pt',map_location='cpu',weights_only=True)['state_dict']
    assert all(torch.equal(v,full[k]) for k,v in head['state_dict'].items())
    frozen_initial=[k for k in full if k.startswith(('conv1.','bn1.','layer1.','layer2.','layer3.')) or k.endswith(('running_mean','running_var','num_batches_tracked'))]
    assert all(torch.equal(full[k],reference[k]) for k in frozen_initial)
    det=torch.load(root/f'fold{fold}_local/detector.pt',map_location='cpu',weights_only=True)
    frozen=[]
    for key,v in det.items():
        if not key.startswith('backbone.body.'):continue
        k=key[len('backbone.body.'):]
        if k.startswith(('conv1.','bn1.','layer1.','layer2.','layer3.')) or k.endswith(('running_mean','running_var','num_batches_tracked')):
            assert torch.equal(v,reference[k]),key;frozen.append(key)
    assert len(frozen)==105
    outputs={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in root.rglob('*') if p.is_file() and any(part.startswith(f'fold{fold}_') for part in p.relative_to(root).parts)}
    results.append({'fold':fold,'initial_fit_only_feature_access_passed':True,'initial_full_model_matches_head':True,'initial_frozen_tensors_verified':len(frozen_initial),'detector_frozen_tensors_verified':len(frozen),'optimizer_steps':local['steps'],'outputs_sha256':outputs})
result={'original_input_files_unchanged':True,'historical_fold0_outputs_unchanged':True,'historical_original_handoff_zip_unchanged':True,'received_code_and_manifest_bytes_unchanged':True,'folds':results,'qualification':'Original old ImageNet checkpoint is loaded through the original torchvision constructor so omitted BN counters get default zero; this does not alter saved models.'}
(S/'audit/final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('REMAINING_FINAL_VERIFICATION_PASSED',flush=True)
