"""Add a standalone supervised baseline and matched PatchCore controls to the handover."""
import csv
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch import nn
from torchvision.models import resnet18

from predict_baseline import BaselinePredictor

BASE=Path(__file__).resolve().parent
H=BASE.parent/'交接文件夹_20261205_无监督光照与专家模型'
TOPIC=H/'统一监督基线专题'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def write(p,r):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(r)
def text(p,s):p.write_text(s,encoding='utf-8-sig')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    focus=load(BASE/'baseline_audit/baseline_focused_audit.json');assert focus['focused_checks_passed']
    pa=load(BASE/'patchcore_comparison/audit.json');assert pa['passed']
    TOPIC.mkdir(exist_ok=False)
    for name in ['代码','模型','结果','审计','案例']: (TOPIC/name).mkdir()
    for name in ['models.py','experiment.py','predict_baseline.py','train_baseline.py','baseline_focus_audit.py','patchcore_same_split.py','patchcore_original.py']:
        shutil.copy2(BASE/name,TOPIC/'代码'/name)
    head=torch.load(BASE/'results/classifiers/global/head.pt',map_location='cpu',weights_only=True)
    original=torch.load(BASE/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
    model=resnet18(weights=None);model.load_state_dict(original);model.fc=nn.Linear(512,1)
    model.layer4.load_state_dict({k.removeprefix('layer4.'):v for k,v in head['state_dict'].items() if k.startswith('layer4.')})
    model.fc.load_state_dict({k.removeprefix('fc.'):v for k,v in head['state_dict'].items() if k.startswith('fc.')})
    frozen_keys=[k for k in original if not k.startswith(('layer4.','fc.'))]
    assert all(torch.equal(model.state_dict()[k],original[k]) for k in frozen_keys)
    threshold=load(BASE/'results/selection_frozen.json')['global']['threshold']
    full=TOPIC/'模型/baseline_resnet18_full.pt'
    torch.save({'format_version':1,'state_dict':model.state_dict(),'threshold':threshold,'frozen_trunk_fp16_boundary':True,
        'preprocess':'RGB resize224 bilinear, /255, fixed ImageNet mean/std; layer3 output rounded through FP16 before layer4',
        'source_head_sha256':focus['baseline_checkpoint_sha256'],'source_pretrained_sha256':focus['initial_weight_sha256']},full)
    for name in ['baseline_test_predictions.csv','baseline_validation_predictions.csv','baseline_all_row_usage.csv']:
        shutil.copy2(BASE/'baseline_audit'/name,TOPIC/'结果'/name)
    shutil.copy2(BASE/'results/classifiers/global/training.csv',TOPIC/'结果/训练逐轮记录.csv')
    shutil.copy2(BASE/'results/specimen_bootstrap_confidence_intervals.json',TOPIC/'结果/实物bootstrap置信区间.json')
    shutil.copy2(BASE/'manifest_1000.csv',TOPIC/'结果/固定清单_1000.csv')
    perlight=[r for r in read(BASE/'results/test_by_known_illumination_posthoc.csv') if r['candidate']=='global'];write(TOPIC/'结果/基线分光照测试结果.csv',perlight)
    for path in (BASE/'baseline_audit').rglob('*'):
        if path.is_file() and path.suffix in ['.json','.csv']:
            dest=TOPIC/'审计'/path.relative_to(BASE/'baseline_audit');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    shutil.copy2(BASE/'baseline_audit_console.log',TOPIC/'审计/专项审计控制台.log')
    shutil.copy2(BASE/'supervised_phase.log',TOPIC/'审计/原始监督训练控制台.log')
    predictions=read(BASE/'baseline_audit/baseline_test_predictions.csv');errors=[r for r in predictions if r['predicted']!=r['image_anomaly']]
    assert len(errors)==10
    for r in errors:
        dest=TOPIC/'案例'/r['img_path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/'data'/r['img_path'],dest)
    write(TOPIC/'案例/基线全部10张误判.csv',errors)
    # Verify the new full checkpoint against the already frozen original test output.
    predictor=BaselinePredictor(full,'cuda');paths=[BASE/'data'/r['img_path'] for r in predictions];values=predictor.predict(paths)
    max_error=max(abs(v['probability_defect']-float(r['score'])) for v,r in zip(values,predictions,strict=True))
    same_decisions=all(v['predicted']==int(r['predicted']) for v,r in zip(values,predictions,strict=True))
    export_check={'full_model_sha256':sha(full),'full_checkpoint_has_no_label_or_filename_lookup':True,
        'all_frozen_stem_to_layer3_weights_equal_official_initialization':True,'all_layer4_and_fc_equal_original_finetuned_checkpoint':True,
        'fresh200_image_max_score_error':max_error,'score_tolerance':.0005,'all200_decisions_match_frozen_baseline':same_decisions,
        'passed':max_error<.0005 and same_decisions}
    save(TOPIC/'审计/完整模型导出核验.json',export_check);assert export_check['passed']
    del predictor;torch.cuda.empty_cache()
    description=f'''统一监督基线：思路、实际代码、模型与结果

这就是前轮报告中AUROC0.991、召回95%的global模型。这里单独补齐便于Jemma和另一位Codex直接使用，未重新挑模型或改测试成绩。

一、模型思路
把问题改为“同一类别电机在各种真实光照下是否有缺陷”的监督二分类。
使用官方ImageNet1K预训练ResNet18获得通用视觉表示，不区分光照，统一学习全部训练光照的正常和缺陷样本。
冻结stem、layer1、layer2、layer3，仅反向微调layer4和1维二分类FC；不是从零训练，也不是PatchCore正常库。
先前光照专家的公共初始化正是这套统一模型；专家再分组微调，本轮没有比它更好。

二、数据与训练
同一固定manifest，train600图（300正常300缺陷，60官方object_name）；validation200图（20个ID）；test200图（20个ID）。
同一ID的10种真实光照同属一个集合。只用image_anomaly作训练目标，不把路径、文件名、照明编号送入神经网络。
RGB resize224双线性、固定ImageNet归一化，保持亮度；增强只有水平翻转。
固定前缀输出采用FP16缓存，训练可变部分仍是float32；部署代码明确复现这一量化边界。
AdamW，lr0.0002，weight_decay0.0001，batch16，seed42，最多35轮，early stopping patience7，BN统计冻结。
实际跑18轮，按validation AUROC优先、validation logloss破平局，保留第11轮（validation logloss0.0132861）。
验证集AUROC1.0并不代表泛化完美；训练样本独立实物只有60个，验证20个，测试20个。
报警概率阈值只用验证集最大化balanced accuracy得到，冻结为{threshold:.16g}，严格大于才判缺陷。

三、冻结测试结果
AUROC0.9910，AP0.9913908，balanced accuracy95%，F1=0.95。
100正常图：TN95，FP5；100缺陷图：TP95，FN5；召回95%，误报率5%。
按实物bootstrap的AUROC95%区间约[0.96718,1]，balanced accuracy约[0.905,0.99]。
全部200条逐图结果、验证200条、18轮训练记录、10张全部误判原图均已提供。

四、数据泄露/机器预习专项核查
600个训练行号、200个验证行号与checkpoint记录逐项相同，不含test行；同官方object_name未跨集合。
初始化文件SHA256与官方ImageNet ResNet18一致，没有加载既往Motor任务的微调模型。
导出的完整模型stem到layer3逐参数等于官方初始化，layer4和FC逐参数等于原始global checkpoint。
冻结模型对test前向后，权重和BN buffer均未变化、未积累梯度。
调用原训练函数fit_head做两次一轮确定性诊断，第二次翻转全部test标签；训练和验证loss、最终参数逐项完全相同，参数最大差0。
读取守卫发现每次只读600训练和200验证特征，test特征读取为0。
诊断不是新研究基线；原模型、选型、阈值和正式测试文件SHA256全部未变。
完整单文件模型重新对200张原图推理，全部报警一致，最大概率数值误差{max_error:.9f}，低于公开0.0005容差。

五、不能保证的边界
用了ImageNet预训练，这不是“完全没有任何先验学习”。没有对ImageNet全部原始训练照片逐张核验，不能绝对证明任何来源从未包含相似/同源图。
这20个test ID都在历史Motor评测中出现过；200张test图中40张是旧I01/I02照片，因此不是项目历史完全未知的外部盲测。
实物ID遵循官方object_name；未独立取得供应方物理追踪表，未据相同三位数字尾号推断Good/NG是否同一原始实物。
本轮没有证据表明模型完全不依赖背景、材质或子类型等捷径；高分不是缺陷定位能力证明。新批次外部验证仍然必要。
核查结论是“未发现本轮训练/选型泄露”，不是“已证明所有来源绝对无预习”。

六、代码和模型入口
模型/baseline_resnet18_full.pt：单文件完整模型，含全部网络参数、冻结阈值和预处理约定；不依赖光照路由文件。
代码/predict_baseline.py：CPU或CUDA推理，不读取任何标签或照明元数据。
python 代码/predict_baseline.py --checkpoint 模型/baseline_resnet18_full.pt --image <电机图.png> --out prediction.csv --device cpu
代码/train_baseline.py：在新的out目录仅重跑统一基线，直接调用原experiment.fit_head。
python 代码/train_baseline.py --study-root ../研究复现/motor_unsup_20261205 --out <不存在的新输出目录>
若原cache不在，会在新输出目录只生成train/validation特征，不读取test照片；重算批次带来的数值差异可能使重跑不逐位一致。
代码/experiment.py和models.py保留实际原训练实现；最初完整入口是experiment.py supervised，全阶段日志已保存。
CPU推理可运行，但正式冻结分数是在所记录的GPU环境产生，不承诺CPU逐位复现GPU概率。

七、与PatchCore的同划分比较
见交接根目录“PatchCore同划分对照/”。PatchCore只用相同train中的300正常图建库，test相同200图。
监督基线额外用了300张训练缺陷图；二者骨干和输入尺寸不同，因此不是等监督信息、等网络预算下的纯算法胜负。
'''
    text(TOPIC/'00_基线模型完整说明.txt',description)
    text(TOPIC/'01_审计结论_先看边界.txt','专项检查通过：未发现本轮训练和选型泄露。\n'+
        '不是严格外部盲测；用了官方ImageNet预训练，未逐张排查其原始训练图。\n'+
        '同函数隔离探针翻转全部测试标签后，参数最大差0，守卫读取测试特征0。原模型和正式结果哈希未变。\n'+
        '具体证据见审计/baseline_focused_audit.json及完整模型导出核验.json；详细范围见00说明。\n')
    # Add the complete matched-split PatchCore results and model artifacts.
    pc=H/'PatchCore同划分对照';shutil.copytree(BASE/'patchcore_comparison',pc)
    for name in ['patchcore_original.py','patchcore_same_split.py']:shutil.copy2(BASE/name,pc/name)
    shutil.copy2(BASE/'patchcore_phase.log',pc/'run.log')
    p=read(BASE/'patchcore_comparison/test_predictions.csv');maps=np.load(BASE/'patchcore_comparison/test_anomaly_maps.npz')
    lookup={r['img_path']:r for r in predictions};metric=read(pc/'metrics.csv')[0]
    # Independently recompute threshold-free pairwise AUROC and decision counts.
    pos=[float(r['score']) for r in p if r['image_anomaly']=='1'];neg=[float(r['score']) for r in p if r['image_anomaly']=='0']
    auc=sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))
    checks={'manual_auroc_matches':abs(auc-float(metric['auroc']))<1e-12,'same_exact_test_paths':set(lookup)=={r['img_path'] for r in p},
        'fp46_fn36_primary':sum(r['image_anomaly']=='0' and r['primary_validation_balanced_accuracy_prediction']=='1' for r in p)==46 and sum(r['image_anomaly']=='1' and r['primary_validation_balanced_accuracy_prediction']=='0' for r in p)==36}
    save(pc/'independent_metric_check.json',{'passed':all(checks.values()),'checks':checks,'pairwise_auroc':auc});assert all(checks.values())
    text(pc/'00_对照结论与监督差异.txt','''PatchCore追加同划分、同测试集对照

训练只用相同train中的300张正常图、30个官方object_name、全部10种真实光照；没有加载旧Motor模型库。
Wide ResNet50-2 ImageNetV1，原预处理256×256，layer2/layer3，候选8192，memory bank1024，num_neighbors9，seed42，batch4。
200张validation和200张test与监督基线完全相同，阈值均在PatchCore测试分数计算前冻结。

模型/规则                         AUROC     误报/100    漏检/100    召回率
监督ResNet18基线（val BAC阈值）     0.9910    5           5           95%
光照2组监督专家（val BAC阈值）      0.9909    6           7           93%
PatchCore（val BAC阈值，主对照）    0.6824    46          36          64%
PatchCore（正常val第95百分位）      0.6824    10          65          35%
PatchCore（正常val均值+3σ）         0.6824    1           83          17%

主对照与监督模型都用验证集balanced accuracy选工作点；PatchCore训练仍只用正常图，但这条阈值规则额外使用验证缺陷标签。
另两条是正常-only校准参考，同一个库、同一批原始分数，不是挑选最优测试阈值。AUROC不依赖阈值。
监督模型训练额外用300张缺陷图，骨干ResNet18/224也不同于PatchCore WideResNet50-2/256；不能归因为相同信息条件下的纯结构优势。
本轮PatchCore是保留既有8192候选/1024库容量的可复现受限基线，不声称代表经过全面调优的PatchCore上限。
追加对照是在先前监督测试结果已被查看后按用户要求完成，属于探索性的同划分对照，不能转称预先盲测。
原监督模型、阈值、测试文件均未改变，所有三条PatchCore工作点均公开。
重跑代码中的历史TORCH_HOME目录只包含官方ImageNet预训练权重缓存，并未读取旧Motor或旧vial记忆库。
''')
    # Record a few deterministic disagreements, using actual PatchCore maps without implying supervised localization.
    cases=pc/'案例';cases.mkdir();font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    selected=[]
    for truth in ['0','1']:
        q=[(i,r) for i,r in enumerate(p) if r['image_anomaly']==truth and r['primary_validation_balanced_accuracy_prediction']!=truth and lookup[r['img_path']]['predicted']==truth]
        selected.extend(sorted(q,key=lambda pair:pair[1]['img_path'])[:3])
    from matplotlib import colormaps
    for idx,r in selected:
        a=maps['maps'][idx];lo=float(a.min());hi=float(a.max())
        heat=(colormaps['inferno']((a-lo)/max(hi-lo,1e-9))[...,:3]*255).astype('uint8')
        grid=Image.new('RGB',(512,325),(250,250,250));draw=ImageDraw.Draw(grid)
        with Image.open(BASE/'data'/r['img_path']) as im:grid.paste(im.convert('RGB').resize((256,256)),(0,45))
        grid.paste(Image.fromarray(heat),(256,45));draw.text((4,4),r['img_path'],font=font,fill='black')
        draw.text((4,23),f"truth={r['image_anomaly']} PC={r['primary_validation_balanced_accuracy_prediction']} supervised={lookup[r['img_path']]['predicted']}",font=font,fill='black')
        draw.text((4,305),'Original | PatchCore map (per-image min/max colors)',font=font,fill='black')
        grid.save(cases/(Path(r['img_path']).parent.name+'_'+Path(r['img_path']).stem+'.png'))
    # Keep the executed source plus all new evidence in the full research tree too.
    research=H/'研究复现/motor_unsup_20261205'
    for name in ['baseline_focus_audit.py','predict_baseline.py','train_baseline.py','patchcore_same_split.py','patchcore_original.py','build_baseline_topic.py']:shutil.copy2(BASE/name,research/name)
    shutil.copytree(BASE/'patchcore_comparison',research/'patchcore_comparison')
    shutil.copy2(BASE/'patchcore_phase.log',research/'patchcore_phase.log')
    weight_folder=H/'研究复现/交接文件夹_20261204_vial/weights/hub/checkpoints';weight_folder.mkdir(parents=True)
    shutil.copy2(BASE.parent/'weights/wide_resnet50_2-95faca4d.pth',weight_folder)
    save(TOPIC/'模型/导出与来源.json',{'full_checkpoint_sha256':sha(full),'source_initial':focus['initial_weight_sha256'],'source_head':focus['baseline_checkpoint_sha256'],'threshold':threshold})
    print('BASELINE_TOPIC_AND_PATCHCORE_ADDED',TOPIC,pc,'FULL_MODEL_PARITY',export_check,flush=True)

if __name__=='__main__':main()
