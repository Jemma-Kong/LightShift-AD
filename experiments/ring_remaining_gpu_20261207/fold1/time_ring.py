"""Time paths A/B on the same GPU and report any drift from paired assessment."""
import csv,json,subprocess,sys
from pathlib import Path
import torch
from torchvision.models import resnet18

def main():
    root=Path(__file__).resolve().parent
    out=root/'fold1_timing';out.mkdir(exist_ok=True)
    first=root/'fold1_initial';local=root/'fold1_local'
    weights=root/'weights/resnet18-f37072fd.pth'
    net=resnet18();net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.fc=torch.nn.Linear(512,1)
    trained=torch.load(first/'training/head.pt',map_location='cpu',weights_only=True)['state_dict']
    net.load_state_dict({**net.state_dict(),**trained})
    checkpoint=out/'classifier.pt'
    threshold=json.loads((first/'summary.json').read_text())['threshold']
    torch.save(dict(input_size=224,frozen_trunk_fp16_boundary=True,threshold=threshold,state_dict=net.state_dict()),checkpoint)
    with (local/'paired_200.csv').open() as f:rows=list(csv.DictReader(f))
    paths=[r['img_path'] for r in rows]
    config=dict(paths=paths,fold=1,image_root=str(root/'data'),classifier_checkpoint=str(checkpoint),detector_checkpoint=str(local/'detector.pt'),detector_source=str(root/'detector_run.py'),imagenet_weights=str(weights),crop_head=str(local/'crop_head.npz'),crop_threshold=json.loads((local/'summary.json').read_text())['threshold'],reference_input_directory=str(local))
    cfg=out/'config.json';cfg.write_text(json.dumps(config),encoding='utf-8')
    results=[]
    for rep,order in enumerate(['AB','BA','AB'],1):
        for arm in order:
            folder=out/f'{arm}{rep}'
            if not (folder/'timing.json').exists():
                subprocess.run([sys.executable,str(root/'benchmark_worker.py'),'--config',str(cfg),'--path',arm,'--repeat',str(rep),'--out',str(folder)],check=True)
            pred=json.loads((folder/'predictions.json').read_text())
            assert [r['path'] for r in pred]==paths
            expected='initial_alarm' if arm=='A' else 'final_alarm'
            t=json.loads((folder/'timing.json').read_text())
            results.append(dict(path=arm,repeat=rep,ms=t['milliseconds_per_input'],decision_differences=sum(int(a[expected])!=b['final_alarm'] for a,b in zip(rows,pred)),FP=sum(a['image_anomaly']=='0' and b['final_alarm']==1 for a,b in zip(rows,pred)),FN=sum(a['image_anomaly']=='1' and b['final_alarm']==0 for a,b in zip(rows,pred))))
    (out/'comparison.json').write_text(json.dumps(results,indent=2));print(results)
if __name__=='__main__':main()
