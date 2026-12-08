"""Create a self-contained cached-feature control handoff, keeping history intact."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,zipfile
import torch

BASE=Path(__file__).resolve().parent;S=BASE/'motor_random_20261208'
DEST=BASE/'交接文件夹_20261208_Motor等量随机专家对照'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def cp(p,q):q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
def main():
    pre=load(S/'audit/preflight.json');study=Path(pre['study']);pack=Path(pre['pack']);audit=load(S/'audit/execution.json');data=load(S/'analysis/results.json')
    assert audit['status']=='complete' and not audit['original_files_changed'] and not audit['input_source_changed']
    assert not DEST.exists();DEST.mkdir()
    for name in ['packet','study','history','audit','analysis','logs','execution_scripts']:(DEST/name).mkdir()
    for p in pack.iterdir():
        if p.is_file():cp(p,DEST/'packet'/p.name)
    required=['manifest_1000.csv','weights/resnet18-f37072fd.pth','cache/trunk_original_flip.npy','results/classifiers/global/head.pt']
    for name in required:cp(study/name,DEST/'study'/name)
    for name in ['experiment.py','models.py','protocol.json','data_provenance.json']:cp(study/name,DEST/'history'/name)
    for name in ['results/test_predictions.csv','results/test_metrics.csv','results/selection_frozen.json','results/environment_and_cache.json','results/classifiers/global/training.csv','results/routers/CAE_KMeans_k2_assignments.npy','results/classifiers/CAE_KMeans_k2/group0/head.pt','results/classifiers/CAE_KMeans_k2/group0/training.csv','results/classifiers/CAE_KMeans_k2/group1/head.pt','results/classifiers/CAE_KMeans_k2/group1/training.csv']:
        cp(study/name,DEST/'history'/name)
    shutil.copytree(S/'results',DEST/'random_results');shutil.copytree(S/'audit',DEST/'audit',dirs_exist_ok=True);shutil.copytree(S/'analysis',DEST/'analysis',dirs_exist_ok=True)
    cp(S/'protocol_frozen.json',DEST/'protocol_frozen.json');cp(S/'source_packet.zip',DEST/'source_packet.zip')
    for name in ['prepare_motor_random.py','run_motor_random_observed.py','analyze_motor_random.py','package_motor_random.py']:
        cp(BASE/name,DEST/'execution_scripts'/name)
    cp(BASE/'reproduce_motor_random.py',DEST/'reproduce_motor_random.py')
    for name in ['motor_random_prepare.log','motor_random_prepare_retry.log','motor_random_run.log','motor_random_analysis.log']:
        cp(BASE/name,DEST/'logs'/name)
    (DEST/'audit/pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    (DEST/'audit/environment.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'cpu_threads':6,'training_seed':42,'routing_ids':[17,29,43],'cudnn_benchmark':False,'cached_features_only':'No end-to-end pixel inference speed measurement was performed in this experiment.'},indent=2),encoding='utf-8')
    assets={str(p.relative_to(DEST)).replace('\\','/'):sha(p) for p in (DEST/'packet').iterdir() if p.is_file()}
    assets.update({'study/'+name:sha(DEST/'study'/name) for name in required})
    (DEST/'required_asset_hashes.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2),encoding='utf-8')
    names={'global':'统一监督模型（历史）','CAE_KMeans_k2':'光照专家 CAE（历史）','random_17':'随机17','random_29':'随机29','random_43':'随机43'}
    table='|模型|FP/100正常|FN/100缺陷|召回|精确率|BAC|AUROC|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in data['historical_models_and_random_metrics']:
        table+=f"|{names[r['model']]}|{r['fp']}|{r['fn']}|{r['recall']:.0%}|{r['precision']:.2%}|{r['balanced_accuracy']:.2%}|{r['auroc']:.4f}|\n"
    report=f'''# Motor 等样本量随机专家：光照分组是否优于随机？

结论：**这次固定开发对照没有显示光照分组稳定优于随机分组。** CAE的AUROC0.9909处于随机0.9792—0.9936范围，两套随机路由的AUROC和BAC更高；统一监督模型仍以FP5/FN5、BAC95%保留较少的总错误。不是只挑随机29的最好召回来宣布另一方法获胜。

## 全部结果

同一200张测试图：正常100、缺陷100，20个实物。每实物十张多光照照片强相关，三套随机路由仍使用同一批图，不能当作600张新独立样本。

{table}
随机FP均值6张、范围3—8；FN均值7.33张、范围4—9；AUROC均值0.98803，范围0.9792—0.9936；BAC均值93.33%，范围91.5%—94.5%。CAE虽然略高于随机均值，仍落在随机波动范围内，并非稳定优势。随机17减少误报但多漏检；随机29减少漏检但增加误报；不能只看单一列。

## 完整思路和控制变量

目标是区分“按成像状态分组的额外作用”与“拆成两个专家/样本容量/任意路由的影响”。输入来自f3011c5 main里的成员一GPU_Motor等量随机专家_1207.zip，28,176字节，SHA256 2efd877d86df1ee88f40d4639b8fa61c82680ddda0db3382e46f3c0aa20a0715；CRC通过，run_control.py/experiment.py/models.py及routes.csv按收到版本运行。

- 复用Motor原60/20/20实物划分：train600、validation200、test200，同实物的照片不跨角色。两个专家分别接收每个实物8/2张；这会让同一实物的照片进入不同专家，但不会跨训练/验证/测试角色，不是该项泄露。
- CAE和随机方案的每角色、每组、每类样本量完全匹配：训练480/120，验证160/40，测试160/40；每组正常/缺陷各半。CAE的100个实物也都是8:2。固定原CAE两组规模和训练方法，不额外搜索随机方案的超参数。
- 三个预先提供路由标识17、29、43；训练RNG在原fit_head内部每次固定42，区分路由种子与训练种子。路由生成实现未在包内提供；按固定表审查/执行，不宣称重新推导其随机生成过程。随机路由按已知图片路径查表，是本批多光照机制对照，不是可对单张新图泛化的部署路由器。
- 每个专家均从原统一模型的同一layer4+FC开始；初始tensor SHA256均为{audit['global_initial_tensor_sha256']}。只训练这两部分，AdamW lr0.0001/weight_decay0.0001，batch16、最多15轮、patience5，原始固定特征/随机水平翻转。BN统计冻结。
- 每个专家只用本组验证图早停/选权重；每套路由合并两组200张验证分数，以balanced accuracy选择一个共同阈值，strict >。保存两权重SHA与阈值后才读本套测试特征。按17→29→43依原代码顺序执行，前一套测试结果不影响后续预设路由、种子或规则。
- 同样的早停规则不保证同训练步数：17两专家各7轮、共266步；29为7/12轮、306步；43为7/10轮、290步，总862步。全部6个head的训练/验证行号、参数变化、BN不变及训练预算见training_budget.csv和audit/execution.json。

## 逐图与实物变化

analysis/paired_test_200.csv并排给出统一、CAE和三个随机方案的路径、标签、组别、分数、阈值及报警；by_object.csv按20个实物汇总。paired_changes.csv分别相对统一模型和CAE列出新增/消除误报、新增/救回漏检的图片和涉及实物数，保留完整路径。随机方案相对CAE的新增漏检集中在hole_1_000、hole_1_001这两个实物，不把多张光照照片误当多件独立证据。

补充paired_object_bootstrap.csv以实物为单位、正常/缺陷分层配对重采样10000次（固定20261208），给FP/FN率差的描述性95%区间。它条件于现有固定模型和这20个测试实物，不包括训练/路由选型不确定性，也不是基于200张独立照片的显著性检验。3套路由不足支持普适或因果结论。

## 执行与数据隔离证据

1. 原清单与包内清单逐行相等，统一head记录的train/validation行号一致；固定特征缓存shape=(2,1000,256,14,14)、float16，完整SHA256 aedf7b680df84e882d22995f3ff66870d588813d78283510356b2a581e1450e7匹配原记录。ImageNet初始化SHA也匹配。
2. 原run_control.py不改，旁路包装器仅作特征索引/角色/组别检查、权重初始化与BN核验、阈值冻结记录；原研究目录禁止写入。读取完整缓存文件做哈希校验不等于把测试特征送入训练。
3. 拟合中的模型特征索引仅本组train，验证只本组validation；测试索引仅在本套路由阈值文件保存后开放。原函数创建包含所有标签的tensor，但损失只索引train，测试标签不用于梯度、选权重或阈值；审计读取标签用于核对角色。完整特征缓存包含各角色的固定eval/no_grad ImageNet输出，不在这些图上更新前缀/数据归一化统计。
4. 正式对照只执行一次，3套路由全部报告；原189个受保护文件/缓存/历史模型/结果SHA未变，收到的8个文件字节也未变。第一次预检仅在把NumPy整数写JSON时失败，修正报告格式后才开始正式GPU训练，两份预检日志保留。
5. 原统一与CAE模型由历史代码/检查点索引、冻结预测/阈值复核，本轮没有重训历史模型。测试实物/图片此前已经被项目观察，且CAE历史由验证选型；本轮是开发机制对照，不是新盲测。ImageNet迁移学习已声明，不能绝对排除原预训练来源重合。

## 文件布局与独立复跑

```text
packet/                 # 收到的8个原始文件
study/                  # 可独立运行必需：清单、固定缓存、初始化、统一head
random_results/         # 三套随机路由、六专家权重/日志、阈值、400行验证+测试输出
history/                # 冻结原统一/CAE预测与指标、CAE两head/路由及原代码
analysis/               # 5模型对比、200图配对、按实物变化、区间、预算
audit/、logs/           # 输入/运行访问守卫、SHA、环境及失败/成功记录
reproduce_motor_random.py
```

完整包包含必要固定特征缓存，可在相容CUDA环境解压后执行 `python reproduce_motor_random.py --out 全新目录`，自动校验required_asset_hashes.json再调用收到的run_control.py；原结果不覆盖。不需要额外下载Motor原图即可重做此缓存特征对照。原图/掩膜未重复打包，缓存及权重按各自来源条件使用。

这是缓存上的layer4+FC微调/评分，不是端到端PNG部署测速，训练墙钟含审计与完整性核验，不与前轮Ring/完整模型推理速度混用。阅读包省略二进制模型和大缓存，只能用于查阅，需要完整包才能独立GPU复跑。

本轮只交接Motor随机专家机制对照，前轮Ring与更早私有跨数据集/消融研究未纳入。公开整理/下载入口由单独发布说明给出；原本地包保留。
'''
    (DEST/'README.md').write_text(report,encoding='utf-8')
    message='Jemma和Codex：Motor等量随机专家三套路由已按原包跑完。相同200张测试图（正常/缺陷各100）：统一模型FP5/FN5，CAE光照专家6/7；随机17为3/9、29为7/4、43为8/9。随机AUROC为0.9936/0.9913/0.9792，CAE0.9909落在范围内，并低于前两套；当前没有稳定的光照分组额外收益证据。不要只挑随机29的96%召回当总体胜出。\n请先看README、analysis/comparison_metrics.csv、paired_test_200.csv、paired_changes.csv、by_object.csv和training_budget.csv。样本量、每实物8:2、同统一模型初始化、相同早停规则均匹配；三套是路由种子，训练固定42。旧结果/缓存只读且哈希未变。完整包含6个新head、固定缓存、原始输入和全部日志，可独立CUDA复跑。原测试已被观察，这是开发机制对照；随机路径查表不是部署路由器。\n'
    (DEST/'给Jemma和Codex.txt').write_text(message,encoding='utf-8')
    hashes={str(p.relative_to(DEST)).replace('\\','/'):sha(p) for p in DEST.rglob('*') if p.is_file()}
    (DEST/'SHA256SUMS.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=DEST.with_suffix('.zip');assert not archive.exists()
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in DEST.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(DEST)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    digest=sha(archive);archive.with_suffix('.zip.sha256.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
    (S/'handoff_qa.json').write_text(json.dumps({'directory':str(DEST),'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'entries':len(hashes)+1,'zip_crc':'passed'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('MOTOR_RANDOM_HANDOFF_COMPLETE',archive.stat().st_size,digest,flush=True)

if __name__=='__main__':main()
