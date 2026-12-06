"""Check frozen backbone/BN and final artifact integrity after execution."""
from pathlib import Path
import hashlib,json
import torch
from torchvision.models import resnet18

S=Path(__file__).resolve().parent/'ring_fold0_20261206'
root=Path(json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))['root'])
pretrained=torch.load(root/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
# The official older checkpoint omits num_batches_tracked. Restore it through
# the same torchvision loader as detector_run.detector (defaults are zero).
reference=resnet18(weights=None);reference.load_state_dict(pretrained)
pretrained=reference.state_dict()
trained=torch.load(root/'fold0_local/detector.pt',map_location='cpu',weights_only=True)
prefix='backbone.body.';checked=[];changed=[]
for key,value in trained.items():
    if not key.startswith(prefix):continue
    k=key[len(prefix):]
    frozen=k.startswith(('conv1.','bn1.','layer1.','layer2.','layer3.'))
    bn_buffer=k.endswith(('running_mean','running_var','num_batches_tracked'))
    if frozen or bn_buffer:
        checked.append(key)
        if not torch.equal(value,pretrained[k]):changed.append(key)
assert not changed,changed
ta=json.loads((S/'audit/training_audit.json').read_text(encoding='utf-8'))
assert ta['status']=='complete' and ta['optimizer_steps']==1908
assert ta['training_images_unique']==317 and ta['training_image_visits']==3804
assert ta['threshold_frozen_before_held'] and not ta['original_input_files_changed']
assert set(ta['image_reads'])=={'fit_boxes/mask','train_detector/fit','fit_crop_head/fit','calibrate/val','held_inference/held'}
assert ta['image_reads']['calibrate/val']==40 and ta['image_reads']['held_inference/held']==40
files={str(p.relative_to(root)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for folder in ['fold0_local','fold0_timing'] for p in (root/folder).rglob('*') if p.is_file() and p.suffix not in ['.pyc']}
original=json.loads((S/'audit/frozen_files_sha256.json').read_text())
changed_inputs=[k for k,v in original.items() if hashlib.file_digest((root/k).open('rb'),'sha256').hexdigest()!=v]
assert not changed_inputs
result={'frozen_backbone_and_all_BN_buffers_equal_to_imagenet':True,'reference_loading':'Official old checkpoint restored through torchvision resnet18.load_state_dict, exactly as source detector constructor; omitted BN num_batches_tracked uses default zero. Prior raw-dict audit failed before comparison completed; preserved in logs. No model or prediction changed.','tensors_checked':len(checked),'mismatches':changed,'original_inputs_changed':changed_inputs,'optimizer_steps_verified':1908,'training_audit_guards_passed':True,'new_artifact_hashes':files}
(S/'audit/final_model_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('FINAL_MODEL_VERIFICATION_PASSED',len(checked),'frozen tensors',len(files),'artifacts',flush=True)
