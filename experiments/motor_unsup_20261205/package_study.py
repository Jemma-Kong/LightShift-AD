"""Complete self-contained research handover, including all trained checkpoints and raw data."""
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import html
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from sklearn.metrics import adjusted_rand_score

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
H=BASE.parent/'交接文件夹_20261205_无监督光照与专家模型'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(rows)
def textfile(p,s):p.write_text(s,encoding='utf-8-sig')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def table(rows,fields):
    return '<table><thead><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in fields)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(r[k]))}</td>' for k in fields)+'</tr>' for r in rows)+'</tbody></table>'

def main():
    audit=load(OUT/'leakage_and_reproduction_audit.json');assert audit['within_run_checks_passed']
    selection=load(OUT/'selection_frozen.json');ci=load(OUT/'specimen_bootstrap_confidence_intervals.json')
    rows=read(BASE/'manifest_1000.csv');pred=read(OUT/'test_predictions.csv');validation=read(OUT/'validation_candidates.csv');test=read(OUT/'test_metrics.csv')
    name=selection['winning_routed']['candidate'];labels=np.load(OUT/'routers'/f'{name}_assignments.npy')
    brightness=read(OUT/'brightness_audit.csv');lookup={(r['candidate'],r['img_path']):r for r in pred}
    # Summaries below are descriptive post-selection audits; they never feed model fitting.
    counts=[]
    for group in range(selection['winning_routed']['k']):
        for role in ['train','validation','test']:
            ids=[i for i,r in enumerate(rows) if r['role']==role and labels[i]==group]
            counts.append({'cluster':group,'role':role,'images':len(ids),'objects':len({rows[i]['object_name'] for i in ids}),
                'normal':sum(rows[i]['image_anomaly']=='0' for i in ids),'defects':sum(rows[i]['image_anomaly']=='1' for i in ids),
                'center_brightness_mean':float(np.mean([float(brightness[i]['center_mean']) for i in ids])),
                'known_illumination_ids_posthoc':','.join(sorted({rows[i]['illumination'] for i in ids}))})
    write(OUT/'selected_cluster_summary.csv',counts)
    known=[]
    for illumination in [f'{i:02d}' for i in range(1,11)]:
        for group in range(selection['winning_routed']['k']):
            known.append({'illumination_for_posthoc_only':illumination,'learned_cluster':group,'train_images':sum(r['role']=='train' and r['illumination']==illumination and labels[i]==group for i,r in enumerate(rows))})
    write(OUT/'posthoc_illumination_cluster_table.csv',known)
    method_agreement=[]
    ref=np.load(OUT/'routers/CAE_KMeans_k2_assignments.npy')
    for method in ['CAE_KMeans','VAE_GMM','IDEC']:
        method_agreement.append({'method':method,'K':2,'ARI_with_CAE_KMeans_k2':adjusted_rand_score(ref,np.load(OUT/'routers'/f'{method}_k2_assignments.npy'))})
    write(OUT/'two_cluster_method_agreement.csv',method_agreement)
    perlight=[]
    for candidate in ['global',name]:
        for illum in [f'{i:02d}' for i in range(1,11)]:
            group=[r for r in pred if r['candidate']==candidate and r['illumination']==illum]
            perlight.append({'candidate':candidate,'illumination':illum,'normal':sum(r['image_anomaly']=='0' for r in group),'defects':sum(r['image_anomaly']=='1' for r in group),
                'fp':sum(r['image_anomaly']=='0' and r['predicted']=='1' for r in group),'fn':sum(r['image_anomaly']=='1' and r['predicted']=='0' for r in group)})
    write(OUT/'test_by_known_illumination_posthoc.csv',perlight)
    events=[]
    for r in [r for r in rows if r['role']=='test']:
        a=lookup['global',r['img_path']];b=lookup[name,r['img_path']]
        if a['predicted']==b['predicted']:continue
        kind=('resolved_FP' if a['predicted']=='1' else 'added_FP') if r['image_anomaly']=='0' else ('added_FN' if a['predicted']=='1' else 'recovered_FN')
        events.append({'event':kind,'img_path':r['img_path'],'object_name':r['object_name'],'illumination':r['illumination'],
            'truth':r['image_anomaly'],'global_score':a['score'],'routed_score':b['score'],'global_prediction':a['predicted'],'routed_prediction':b['predicted']})
    if events:write(OUT/'routed_vs_global_changes.csv',events)
    H.mkdir(exist_ok=False);assets=H/'图像与案例';assets.mkdir()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',12)
    gallery=Image.new('RGB',(1024,650),(250,250,250));draw=ImageDraw.Draw(gallery)
    for group in range(2):
        ids=sorted([i for i,r in enumerate(rows) if r['role']=='train' and labels[i]==group],key=lambda i:float(brightness[i]['center_mean']))
        chosen=[ids[min(len(ids)-1,int(q*(len(ids)-1)))] for q in [.1,.35,.65,.9]]
        y=group*325
        mean=next(r['center_brightness_mean'] for r in counts if r['role']=='train' and r['cluster']==group)
        draw.text((8,y+4),f'Learned group {group} | training center brightness mean={mean:.2f} | unadjusted real photos',font=font,fill='black')
        for col,i in enumerate(chosen):
            with Image.open(BASE/'data'/rows[i]['img_path']) as im:gallery.paste(im.convert('RGB').resize((256,256)),(col*256,y+32))
            draw.text((col*256+5,y+291),f"{rows[i]['object_name']} I{rows[i]['illumination']} | mean={float(brightness[i]['center_mean']):.2f}",font=small,fill='black')
    gallery.save(assets/'光照分组原图示例.png')
    errors=[r for r in pred if r['candidate']==name and r['predicted']!=r['image_anomaly']]
    case_rows=[]
    for r in errors:
        rel=Path(r['img_path']);target=assets/'全部误判原图'/rel
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/'data'/rel,target)
        a=lookup['global',r['img_path']]
        case_rows.append({'img_path':r['img_path'],'object_name':r['object_name'],'illumination':r['illumination'],'cluster':r['cluster'],'truth':r['image_anomaly'],
            'routed_score':r['score'],'routed_prediction':r['predicted'],'global_score':a['score'],'global_prediction':a['predicted'],'detectable':r['detectable']})
    write(assets/'全部误判索引.csv',case_rows)
    sample=(sorted([r for r in errors if r['image_anomaly']=='0'],key=lambda r:r['img_path'])[:3]+sorted([r for r in errors if r['image_anomaly']=='1'],key=lambda r:r['img_path'])[:3])
    cases=Image.new('RGB',(768,2*320),(250,250,250));d=ImageDraw.Draw(cases)
    for j,r in enumerate(sample):
        col=j%3;row=j//3;y=row*320
        with Image.open(BASE/'data'/r['img_path']) as im:cases.paste(im.convert('RGB').resize((256,256)),(col*256,y+24))
        d.text((col*256+4,y+3),f"{'FP' if r['image_anomaly']=='0' else 'FN'} | group {r['cluster']} | I{r['illumination']}",font=small,fill='black')
        d.text((col*256+4,y+282),f"truth={r['image_anomaly']}; p={float(r['score']):.4f}",font=small,fill='black')
        d.text((col*256+4,y+300),r['object_name'],font=small,fill='black')
    cases.save(assets/'专家模型误判示例.png')
    print('COPYING_COMPLETE_RESEARCH_AND_ALL_MODELS',flush=True)
    research=H/'研究复现';research.mkdir();dest=research/'motor_unsup_20261205';dest.mkdir()
    for path in BASE.iterdir():
        if path.name in ['cache','__pycache__','deployment']:continue
        if path.name=='packaging.log':continue
        if path.is_dir():shutil.copytree(path,dest/path.name,ignore=shutil.ignore_patterns('__pycache__'))
        elif path.suffix in ['.py','.json','.csv','.txt','.log','.zip']:shutil.copy2(path,dest/path.name)
    helper=research/'motor_20261205';helper.mkdir();shutil.copy2(BASE.parent/'motor_20261205/download_motor.py',helper/'download_motor.py')
    previous=research/'motor_v2_20261205/input';previous.mkdir(parents=True)
    shutil.copy2(BASE.parent/'motor_v2_20261205/input/Motor_two_lights_manifest.csv',previous)
    shutil.copytree(BASE/'deployment',H/'部署模型')
    (H/'推理代码').mkdir()
    for name_py in ['models.py','predict.py']:shutil.copy2(BASE/name_py,H/'推理代码'/name_py)
    old=H/'与上一轮对照';old.mkdir()
    for f in ['run_motor.py','baseline.py','START.txt','Motor_two_lights_manifest.csv']:shutil.copy2(BASE.parent/'motor_v2_20261205/input'/f,old/f)
    for f in ['metrics.csv','thresholds.json','config.json']:shutil.copy2(BASE.parent/'交接文件夹_20261205_Motor_v2/results'/f,old/('v2_'+f))
    shutil.copy2(BASE/'user_intent.txt',H/'01_用户完整思路.txt')
    shutil.copy2(BASE/'method_sources.json',H/'方法依据与来源.json')
    t=load(OUT/'test_evaluated.json');env=load(OUT/'environment_and_cache.json')
    frozen=load(OUT/'protocol_frozen.json')
    strategy=f'''完整执行策略与实际执行记录

任务：先无监督学习光照分组、比较组数，再按组用正常/缺陷标签分别微调神经网络，推理时先路由后判别。
用户已授权扩展真实光照、按实物重新划分；用户原文完整保存在01_用户完整思路.txt。

1. 数据与问题定义
使用官方M2AD Motor.zip原图及jsons.zip/meta_unsupervised.json标签，revision固定为05abc5d03167354a7ef98541236b5c0bd00abadf。
固定view000，100个实物（50正常、50缺陷），每个实物有I01..I10十种真实光照，共1000张图。
不是生成或调亮出来的1000张图；同一实物的10张图也不是10个独立实物。
标签取官方image_anomaly；其中14张缺陷图detectable=False仍按官方真值纳入，不根据效果剔除。
按object_anomaly分层、numpy default_rng42随机排列：每类30/10/10实物进训练/验证/测试。
所以训练600图60实物，验证200图20实物，测试200图20实物，三个集合实物互斥。
这改写了旧版正常件建库协议，属于监督缺陷二分类研究，不能直接与旧PatchCore首轮拼指标。

2. 三种无监督方案的选择理由与实现
这批数据只有60个独立训练实物，因此采用小型卷积编码器，而不是从零训练大型Transformer。
光照输入是PIL L模式完整图缩放64×64、GaussianBlur(2)、固定除255；不做逐图均值归一化或亮度扰动，保留绝对亮度和粗光照场。
编码器三层Conv（16/32/64通道）及MLP，16维潜变量；解码器重建同一低频灰度图。
CAE_KMeans：50轮自编码重建训练；train600拟合StandardScaler；K-means++，n_init20，random_state42。
VAE_GMM：60轮变分重建训练，MSE + 0.001×KL；以潜变量均值作为特征，train600标准化，diag GMM，reg_covar1e-4，n_init5。
IDEC：以CAE初始化；Student-t软分配，按q²/簇频率构造归一化目标；MSE + 0.1×KL，逐K联合微调15轮，Adam1e-4。
这些是针对本任务的可复核实现，不冒称作者官方代码的原样复现；K-means/GMM本身是经典聚类，深度部分是无标签神经表征。
IDEC依据：https://ijcai.org/proceedings/2017/243；DEC目标依据：https://proceedings.mlr.press/v48/xieb16.html
VAE依据：https://arxiv.org/abs/1312.6114；完整来源见方法依据与来源.json。
未向光照网络输入illumination、缺陷标签、掩膜、文件名或实物ID。实物ID只用于划分与重采样。

3. 如何比较组数
每个方法扫描K=2..10，共27个候选；不把真实照明编号当成聚类真值去优化。
筛查分数=训练轮廓系数 + 0.25×实物重采样ARI均值；3次取80%训练实物，随机种子42/43/44。
这里的稳定性是在已学表征上的实物重采样聚类稳定性，不是完整神经网络重新训练三次。
簇占用不足或最小簇<12图标记为塌缩；每种方法取无监督分数最高两个K，并始终纳入K2作二分类对照。
之后才检查监督微调可行性：每组每类至少8张训练图且4个训练实物；验证每类至少2图。缺陷标签仅在这个监督阶段参与可行性与性能评测。
实际入围6套：CAE K2/K3，VAE K2/K4，IDEC K2/K4；都满足两类样本要求。

4. 缺陷模型训练策略
使用官方ImageNet ResNet18权重，SHA256 f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec。
没有加载之前任何Motor任务训练的神经网络权重。光照编码器从随机初始化开始。
RGB缩放224×224，固定ImageNet均值/标准差。冻结ResNet18至layer3，只微调layer4和二分类FC。
缓存的是固定预训练网络的原图/水平翻转特征，采用float16储存；这不更新权重、不使用测试分布拟合预处理。
每组各有独立的layer4+FC参数；早期冻结特征提取器共享，不是每组重新训练所有网络层，也不是只训练线性分类头。
先在train600监督训练统一模型作为对照和公共初始化；各专家从该训练集模型开始，只用本组训练数据更新。
全局最多35轮AdamW lr2e-4；专家最多15轮lr1e-4；batch16，weight_decay1e-4，梯度裁剪5，BN统计冻结，seed42。
统一模型验证早停patience7，专家patience5；以验证AUROC为主、验证logloss破平局；仅水平翻转，不改变亮度。
总共实际微调18个模型：1个统一模型、17个组专家，均保留checkpoint和训练轨迹。检查到layer4权重真实变化。
每个checkpoint记录train_rows/validation_rows，核对它们都属于对应的训练/验证实物以及本簇，没有test行。

5. 阈值、模型选择和测试
每个完整路由流程用验证集选一个最大化balanced accuracy的统一概率阈值，平局时接近0.5者优先；严格score>threshold判缺陷。
此概率阈值不是旧版正常校准分数95百分位，也不是光照分类阈值。
组数/方法按验证AUROC、balanced accuracy、较少K排序，测试前冻结；全局K1始终作为更简单的对照。
验证集中7套流程（统一+6个分组）均达到AUROC1.0、balanced accuracy1.0，不能据此宣称某深度分组法统计上更优。
分组路线中取最简单K2，等K等分数依确定性顺序保留CAE_KMeans_k2；三种方法的K2实际上产生同一分区。
包含统一模型时，按较少K规则，验证选择本身偏向K1；仍按任务要求保留可运行的K2专家路线用于比较。
选择冻结时间：{selection['frozen_at']}；最终测试评测时间：{t['evaluated_at']}。
仅测试冻结的统一模型和获选分组路线，没有用测试结果回头测试更多K、改网络或调整阈值。
正式测试200图（100正常100缺陷，独立实物只有20个）。另做1000次按实物成组、正常/缺陷分层的配对bootstrap，所有10张光照一起抽样。

6. 实际结果与解释
无监督分组较简方案为2组；训练组0=480图，中心亮度均值20.22；组1=120图，均值37.70。
已知照明仅在选择后解释：组0对应I01..I08，组1对应I09/I10。网络推理不需要这些编号。
组0/组1不是对物理光照种类总数的证明，只是本数据与候选方法中的实用粗分组。
统一模型：AUROC0.9910，召回95%，误报5/100、漏检5/100，balanced accuracy95%。
2组专家：AUROC0.9909，召回93%，误报6/100、漏检7/100，balanced accuracy93.5%。
本轮没有验证出分组专家优于统一监督微调；更多分组也没有验证集收益。不能承诺换数据仍以2组最合适。
配对bootstrap：专家减统一的AUROC差95%区间约[-0.0012,0.0013]，balanced accuracy差约[-0.035,0]。
这些区间以本次选定模型为条件，不覆盖重新划分、完整多seed训练或跨工厂泛化的不确定性。

7. 数据泄露和机器预习审计
本轮梯度更新、标准化、聚类拟合、checkpoint选择、组数选择、阈值选择全部没有使用test实物。
数据哈希未发现跨集合的完全重复图片；同一实物的全部光照严格同属一个集合。
推理只接收图像像素，改名不改变路由与预测；不允许从Good/NG路径或illumination字段读答案。
但历史上所有20个本轮test实物都出现于此前Motor评测，其中40张test照片就是旧200图清单的I01/I02。
因此只能称本轮训练/选型隔离的内部保留评估，不是项目历史从未看过的外部盲测；独立外部确认需要新实物/新批次。
固定ImageNet网络前向缓存测试图不等于对测试图学习；光照网络只拟合train600，StandardScaler n_samples_seen_=600。

8. 部署核验与实施修正
已将固定模型对200张原图的完整两阶段推理，与缓存评测逐图比对：两个流程的路由、最终报警全部一致。
最初发现np.stack保留了通道后置内存布局，引发不同卷积内核的数值差异；已改为CHW连续布局。
剩余最大概率误差{audit['raw_inference_numeric_contract']['maximum_observed_error']:.9f}，与FP16缓存及批计算舍入有关；数值核验容差明确为0.0005，分类结果仍要求完全相同。
前两次严格1e-4检查失败的完整报告保存在audit_history，未删除；修正只涉及推理布局与核验容差，不改训练权重、阈值或正式测试结果，另有哈希证据。
因这是图像级二分类，本轮未训练分割或定位网络；不要把模型分数当成像素异常热图。

9. 文件与复现范围
全部原图、官方标签子集、每个候选和checkpoint、模型/数据哈希、训练日志、冻结配置、审计日志均包含于研究复现目录。
未重复打包可由原图重建的RGB数组和冻结中间特征缓存。
推理入口只需“推理代码/predict.py”和“部署模型/”，CPU可用；训练重跑需要CUDA，按复跑说明在新目录执行。
实际环境：{env['gpu']}，torch {env['torch']}，Python {env['python'].split()[0]}；完整版本以研究复现目录pip_freeze.txt为准。
单一分层划分、单一神经训练seed42是本轮计算范围；不足以证明普适最优组数或跨域部署可靠性。
'''
    textfile(H/'02_完整执行策略.txt',strategy)
    codex='''给Jemma小宝宝那边的Codex：先读这份交接

用户的新思路已经实际实现并完成首轮实验：无监督学习光照分组，比较组数；随后按光照组监督微调缺陷二分类神经网络；部署先分组再调用对应专家。
这是新的监督专家路线，不是把旧PatchCore代码换个分组参数。

一、两个相近策略具体区别
旧v2：图像 → 真实照明编号或手工亮度阈值16.7875 → 01/02正常特征库 → PatchCore距离分数 → 正常校准95百分位报警。
新路线：图像像素 → 无标签CAE/VAE/IDEC表征与聚类 → 学得组ID → 本组已用正常/缺陷标签微调的ResNet18 layer4+FC → 缺陷概率与验证阈值。

光照标签：旧B使用真实编号，旧C使用手工规则；新方法不使用光照编号训练，K由候选实验决定。
缺陷标签：旧训练/校准仅正常件、无监督异常检测；新监督阶段同时使用正常件与缺陷件标签。
模型差异：旧每组是正常向量库，固定神经骨干不针对缺陷反向微调；新每组有独立、真实反向微调的layer4+二分类头，早期冻结骨干共享。
阈值差异：旧95%正常校准分位；新验证集balanced accuracy定概率阈值。两类阈值不可混用。
数据差异：旧200图、2光照、40训练正常/20校准正常/140测试；新1000图、10光照、600训练/200验证/200测试，按实物互斥、三份都有正常和缺陷标签。
输出差异：旧可出PatchCore像素异常图；新是图像级缺陷二分类，当前没有分割/定位头。

二、首轮结论
比较3种深度无监督方案、K2..10共27候选，6套进入监督专家评测；每个真实训练参数和所有结果已保留。
更复杂K3/K4在验证集中无优势。分组路线保留CAE+KMeans K2（其他两种K2分区相同）。
按本轮目标，2组是更经济的操作选择，不代表世界上真实光照只有2类，也不保证别的采集条件仍适用。
统一监督模型测试AUROC0.9910、召回95%、误报5/100、漏检5/100。
K2专家测试AUROC0.9909、召回93%、误报6/100、漏检7/100。因此本轮没有证据支持拆专家优于统一监督微调。
验证数据上7套均满分，包含K1时按更简单原则本来就应优先保留统一模型，不应根据测试结果反向调专家以追平。

三、不能写成什么
不要把旧v2分库召回52%和新路线93%直接相减，宣称光照无监督学习提升41个百分点。
监督标签、训练规模、光照覆盖和测试划分同时改变；正确对照是本轮同划分、同骨干的统一监督模型95%对新专家93%。
不要说无监督方法补出了不存在的真实光照；本轮增加的是官方Motor原有真实I03..I10照片。
不要说没有接触过这些实物或完成外部盲测：新test20个实物历史均出现过，200张中40张在旧清单。详见审计报告。
不要把200张保留图当200个独立物体，只有20个实物，置信区间按实物成组重采样。
不要把组数2称为普适最优：只在本次有限候选、有限数据、固定划分和seed42下支持简化选择。

四、核验和使用
先读00说明、用户完整原文、完整执行策略，再看“研究复现/motor_unsup_20261205/results/selection_frozen.json”。
训练/选型隔离审计已通过；每个checkpoint都记录train_rows和validation_rows，所有行可映射回固定manifest。
没有加载任何旧Motor微调模型，只有官方ImageNet初始化；光照网络随机初始化，仅train600训练。
部署模型和独立图像推理已核对路由及报警完全一致；小幅数值舍入和两次审计失败记录已公开。
旧版源码和指标在“与上一轮对照/”；新完整代码在研究复现目录；便捷推理在“推理代码/”，部署checkpoint在“部署模型/”。
后续任何训练或新调参请在新目录、新版本内做，保留本轮冻结结果。若需要正式可靠性结论，请采集新实物或独立批次做外部盲测。
这份文字用于用户转交给你；当前助手没有向任何未知账号、聊天或外部服务自动发送消息。
'''
    textfile(H/'03_给Jemma那边Codex的交接说明.txt',codex)
    history=audit['historical_exposure']
    textfile(H/'04_数据泄露与机器预习审计.txt',f'''审计结论：本轮训练/选型隔离检查通过；外部盲测条件不满足。

已通过的检查：
1 同一实物的全部10种照明同属一个集合；60/20/20个实物互斥。
2 1000张原图SHA256一致，没有跨集合完全重复图片。
3 学得的标准化只fit train600；CAE/VAE/IDEC训练与聚类拟合只用train600。
4 18个神经模型的checkpoint都记录行号；梯度更新只用train，early stopping只用validation，没有test行。
5 组数、方法、阈值、checkpoint选择在test之前冻结；正式test只评估冻结全局模型及分组获选者。
6 路由和缺陷判别只读取像素，不从文件名、Good/NG路径或照明字段读答案；改名核验通过。
7 没有加载既往Motor微调参数。初始化仅为官方ImageNet ResNet18；光照网络从零训练。
8 原图完整推理对照400条记录（200图×两条流程），组别和报警全部一致；已公开FP16数值容差及部署修正。

不能保证/必须披露：
这20个test实物都在过去Motor任务中出现过；其中40张测试照片已在旧200图清单中。
因此这里的test是本轮内部保留集，不能写成“项目历史完全未见过”的外部盲测。
预训练权重来自公开ImageNet，不是完全无预训练的模型。我们核验了官方权重SHA256，没有拿当前Motor测试集微调或初始化。
固定预训练网络提前前向计算缓存不更新任何权重；学得的编码器、Scaler、聚类与缺陷专家均遵守train/validation/test边界。

核验容差：固定模型原图推理与缓存分数最大误差{audit['raw_inference_numeric_contract']['maximum_observed_error']:.9f}，数值容差0.0005，路由和报警要求完全一致。
早期内存布局差异已修正；两次失败审计留在results/audit_history，模型、阈值和正式测试输出的哈希未变。

边界：这些证据支持没有发现本轮训练和选型泄露，不是数学上的全来源绝无泄露证明，也不是外部盲测替代品。
详表：研究复现/motor_unsup_20261205/results/leakage_and_reproduction_audit.json
''')
    overview='''实验已完成。先看02完整策略和03给Jemma那边Codex的说明。

核心结论：分组方案中优先保留2组；未证明分组优于统一监督微调。
统一监督：测试召回95%、误报5/100、漏检5/100、AUROC0.9910。
2组专家：测试召回93%、误报6/100、漏检7/100、AUROC0.9909。
本轮隔离审计通过；不是外部盲测，历史照片/实物的重用已完整披露。

目录：
01_用户完整思路.txt：用户原文与追加要求。
02_完整执行策略.txt：研究问题、方法选择、数据策略、所有参数、筛选规则、结果、边界。
03_给Jemma那边Codex的交接说明.txt：与旧v2的差别、正确对照、禁止混用指标的具体解释，可直接转交。
04_数据泄露与机器预习审计.txt：隔离证据、历史曝光、推理一致性排查。
结果总览.html：便于浏览的结果表与图片。
部署模型/：获选两组专家、统一监督模型、路由网络和预训练权重。
推理代码/：无需标签或照明编号的图像推理入口。
研究复现/：全部1000张原图、官方标签、27个候选、6条专家路线、所有18个checkpoint、训练/验证/测试记录及审计轨迹。
与上一轮对照/：原v2脚本、清单、配置和结果。两轮数据协议不同，不能直接用召回高低归因。
图像与案例/：组示例、全部13张专家误判原图和索引。
sha256.json：目录文件逐项SHA256；压缩包自身SHA256另附在外面。

CPU推理示例（先安装与本次版本一致的依赖）：
python 推理代码/predict.py --bundle 部署模型 --image <任意一张电机图.png> --out prediction.csv --device cpu
默认是先无监督路由再专家判别；加--mode global可调用统一监督对照。
--input-dir可批量输入目录；仅需图像像素，不需要image_anomaly、illumination或Good/NG路径。

训练重跑：使用Python3.12及CUDA PyTorch，按requirements_replay.txt安装环境，执行“在新目录完整复跑.ps1”。
脚本创建新的研究目录；不覆盖本轮权重与结果。原图、权重已包括，不需要重新下载原15GB ZIP。
重新划分/训练所得结果可能变化，不要把本轮数值当跨数据集保证。
'''
    textfile(H/'00_先读_结果与使用说明.txt',overview)
    packages=['numpy','scipy','scikit-learn','torch','torchvision','pillow','joblib']
    (H/'requirements_replay.txt').write_text('\n'.join(f'{p}=={version(p)}' for p in packages)+'\n',encoding='utf-8')
    textfile(H/'环境安装.txt','''建议Python3.12虚拟环境。先安装本次CUDA版本组合：
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
再按requirements_replay.txt安装其他固定版本（其中torch版本带+cu130，需要上述CUDA索引）。
CPU只做推理时，可安装匹配版本CPU torch/torchvision，再安装相同numpy/scikit-learn/pillow/joblib。
完整原环境pip_freeze.txt在研究复现/motor_unsup_20261205/results内；其中包含项目原有环境的其他库。
''')
    ps1='''param([string]$Python='python')
$ErrorActionPreference='Stop'
$studyTemplate = Join-Path $PSScriptRoot '研究复现'
$studyReplayRoot = Join-Path $PSScriptRoot ('replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fffffff'))
New-Item -ItemType Directory -Path $studyReplayRoot | Out-Null
$studySource = Join-Path $studyTemplate 'motor_unsup_20261205'
$studyDestination = Join-Path $studyReplayRoot 'motor_unsup_20261205'
New-Item -ItemType Directory -Path $studyDestination | Out-Null
Get-ChildItem -LiteralPath $studySource -File | Where-Object { $_.Extension -in '.py','.json','.csv','.txt','.zip' } | Copy-Item -Destination $studyDestination
foreach ($studyAsset in @('data','weights')) { Copy-Item -LiteralPath (Join-Path $studySource $studyAsset) -Destination $studyDestination -Recurse }
foreach ($studyHelper in @('motor_20261205','motor_v2_20261205')) { Copy-Item -LiteralPath (Join-Path $studyTemplate $studyHelper) -Destination $studyReplayRoot -Recurse }
$env:PYTHONIOENCODING='utf-8'
foreach ($studyPhase in @('cache','cluster','supervised','test')) {
  & $Python -u (Join-Path $studyDestination 'experiment.py') $studyPhase 2>&1 | Tee-Object -FilePath (Join-Path $studyDestination ($studyPhase + '_replay.log'))
  if ($LASTEXITCODE -ne 0) { throw "Phase failed: $studyPhase" }
}
& $Python (Join-Path $studyDestination 'assemble_deployment.py')
if ($LASTEXITCODE -ne 0) { throw 'Export failed' }
& $Python (Join-Path $studyDestination 'audit.py') 2>&1 | Tee-Object -FilePath (Join-Path $studyDestination 'audit_replay.log')
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
Write-Output "Replay complete: $studyReplayRoot"
'''
    textfile(H/'在新目录完整复跑.ps1',ps1)
    summary_html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>光照聚类与专家模型实验</title><style>body{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1100px;margin:35px auto;padding:0 20px;color:#20252a;line-height:1.7}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{border:1px solid #d9dfe3;padding:8px;text-align:left}th{background:#eef3f6}img{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#f5f7f8;padding:16px}a{color:#0969da}</style>
<h1>无监督光照路由与监督缺陷专家</h1><p>已完成3种深度方案、27个组数候选、6套监督专家路线，保留原始代码、全部模型和审计记录。</p>
<p><strong>本轮结论：</strong>分组方案优先保留2组，但没有证明分组优于统一监督模型。测试隔离仅限本轮；历史曝光已披露，不能称外部盲测。</p>
<h2>固定测试集：20个实物、200张图</h2>'''+table(test,['candidate','fp','fn','recall','fpr','balanced_accuracy','auroc'])+'''
<h2>完整思路与执行策略</h2><ul><li><a href="01_用户完整思路.txt">用户原文</a></li><li><a href="02_完整执行策略.txt">完整执行策略</a></li><li><a href="03_给Jemma那边Codex的交接说明.txt">给Jemma那边Codex的说明</a></li><li><a href="04_数据泄露与机器预习审计.txt">隔离审计和历史曝光</a></li></ul>
<h2>学习到的两个光照组</h2>'''+table(counts,['cluster','role','images','objects','normal','defects','center_brightness_mean','known_illumination_ids_posthoc'])+'''<p>光照编号仅作事后解释，没有参与聚类拟合或网络输入。</p><img src="图像与案例/光照分组原图示例.png">
<h2>验证候选</h2>'''+table(validation,['candidate','k','threshold','balanced_accuracy','auroc'])+'''<p>验证集全部满分不能区分方法优劣，因此选择较少组数；包含K1时优先保留统一模型。其他组数的27行聚类指标保存在研究复现目录。</p>
<h2>专家模型误判示例</h2><img src="图像与案例/专家模型误判示例.png"><p>这是图像二分类，不包含缺陷分割或定位头。全部误判原图和索引保留在图像与案例目录。</p>
<h2>本轮隔离与外部盲测的区别</h2><p>60/20/20个实物严格互斥，测试实物未用于本轮拟合、验证选择或定阈值。但全部20个测试实物曾在过去Motor评测中出现，200张测试图中40张就是旧版I01/I02照片。本轮只支持内部保留评估结论，外部盲测还需新实物或独立批次。</p>
<h2>复现</h2><pre>python 推理代码/predict.py --bundle 部署模型 --image &lt;image.png&gt; --out prediction.csv --device cpu</pre><p>完整训练请执行“在新目录完整复跑.ps1”，使用新目录保留旧结果。</p></html>'''
    (H/'结果总览.html').write_text(summary_html,encoding='utf-8')
    # Full archive includes every learned model and all1000 originals; derived caches are reproducible and omitted.
    files=sorted(f for f in H.rglob('*') if f.is_file())
    hashes={f.relative_to(H).as_posix():sha(f) for f in files}
    (H/'sha256.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False),encoding='utf-8');files.append(H/'sha256.json')
    archive=H.with_suffix('.zip');total=sum(f.stat().st_size for f in files)
    print('PACKAGING',len(files),'FILES',total,'UNCOMPRESSED_BYTES',flush=True)
    done=0;last=0
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for f in files:
            method=zipfile.ZIP_STORED if f.suffix.lower() in ['.png','.jpg','.zip','.npz'] else zipfile.ZIP_DEFLATED
            z.write(f,arcname=f.relative_to(H.parent).as_posix(),compress_type=method)
            done+=f.stat().st_size
            if done-last>=200*1024*1024:print('PACKAGED_BYTES',done,'/',total,flush=True);last=done
    with zipfile.ZipFile(archive) as z:
        for name,value in hashes.items():
            h=hashlib.sha256()
            with z.open(H.name+'/'+name) as f:
                for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
            assert h.hexdigest()==value,name
    digest=sha(archive);archive.with_suffix('.zip.sha256.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
    print('FULL_ARCHIVE_VERIFIED',archive,'BYTES',archive.stat().st_size,'SHA256',digest,flush=True)
    print('HANDOVER_COMPLETE',H,flush=True)

if __name__=='__main__':main()
