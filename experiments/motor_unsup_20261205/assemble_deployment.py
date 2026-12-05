"""Export the preselected routed winner and the global control for fresh-image inference."""
import json
from pathlib import Path
import shutil

BASE=Path(__file__).resolve().parent
def main():
    results=BASE/'results';selection=json.loads((results/'selection_frozen.json').read_text(encoding='utf-8'))
    winner=selection['winning_routed'];name=winner['candidate'];bundle=BASE/'deployment';bundle.mkdir(exist_ok=False)
    shutil.copy2(BASE/'weights/resnet18-f37072fd.pth',bundle/'resnet18-f37072fd.pth')
    shutil.copy2(results/'classifiers/global/head.pt',bundle/'global.pt')
    shutil.copy2(results/'routers'/f'{name}.joblib',bundle/'router.joblib')
    import joblib
    router=joblib.load(bundle/'router.joblib');shutil.copy2(results/'routers'/router['encoder'],bundle/'router_encoder.pt')
    (bundle/'experts').mkdir()
    for group in range(winner['k']):shutil.copy2(results/'classifiers'/name/f'group{group}/head.pt',bundle/'experts'/f'group{group}.pt')
    metadata={'routed':winner,'global':selection['global'],'validation_best_including_global':selection['best_including_global'],
        'router_input':'PIL L full resize64x64 + GaussianBlur(2), fixed /255; no metadata or labels required',
        'classifier_input':'RGB resize224x224, /255 and fixed ImageNet mean/std; trunk through layer3 with fp16 rounding, then group-specific fine-tuned layer4+FC',
        'model_sharing':'ImageNet trunk through layer3 is frozen and shared; each expert has independently fine-tuned layer4+FC parameters',
        'decision_rule':'probability_defect > frozen validation threshold',
        'training_warm_start':'Each expert starts from globally fine-tuned training-only checkpoint, then updates using its own cluster only',
        'selection_frozen_at':selection['frozen_at']}
    (bundle/'deployment.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('DEPLOYMENT_EXPORTED',bundle)

if __name__=='__main__':main()
