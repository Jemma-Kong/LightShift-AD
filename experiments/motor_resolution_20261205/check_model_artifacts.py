"""Verify the six exported full networks against source prefix and fitted heads."""
import hashlib,json
from pathlib import Path
import torch
BASE=Path(__file__).resolve().parent;STUDY=BASE.parent/'motor_unsup_20261205'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 source=torch.load(STUDY/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True);protocol=json.loads((BASE/'protocol_frozen.json').read_text(encoding='utf-8'));audit=[]
 for size in [224,448]:
  for fold in [0,1,2]:
   root=BASE/f'dev_{size}_fold{fold}';head=torch.load(root/'training/head.pt',map_location='cpu',weights_only=True);full=torch.load(root/'baseline_resnet18_full.pt',map_location='cpu',weights_only=True);state=full['state_dict'];plan=protocol['fold_plans'][fold]
   assert head['train_rows']==plan['train_rows'] and head['validation_rows']==plan['validation_rows'];assert full['input_size']==size and full['frozen_trunk_fp16_boundary']
   prefix=[k for k in source if not k.startswith(('layer4.','fc.'))];assert all(torch.equal(state[k],source[k]) for k in prefix)
   assert all(torch.equal(state[k],v) for k,v in head['state_dict'].items());assert head['layer4_weight_delta_l2']>0
   audit.append({'size':size,'fold':fold,'prefix_tensor_count':len(prefix),'frozen_prefix_exactly_equals_ImageNet':True,'exported_layer4_and_fc_exactly_equal_trained_head':True,'layer4_weight_delta_l2':head['layer4_weight_delta_l2'],'epochs':head['epochs_run'],'head_sha256':sha(root/'training/head.pt'),'full_network_sha256':sha(root/'baseline_resnet18_full.pt')})
 out=BASE/'analysis/model_artifact_audit.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8');print('ALL_SIX_MODEL_ARTIFACTS_VERIFIED',flush=True)
if __name__=='__main__':main()
