"""Build the three questions report from fixed results, without fitting anything."""
from pathlib import Path
import csv,json

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def report_text():
    data=load(S/'analysis/threefold_results.json');rows=[]
    table='|折（代码编号）|正常/缺陷|初检FP/FN|漏检入选/总漏检|救回图/涉及实物|新增正常误报|复查FP/FN|A/B ms每图|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    runtime='|折|GPU A三次FP/FN|GPU B三次FP/FN|B相对离线路由差异|B相对离线最终报警差异|\n|---|---|---|---|---|\n'
    for result in data['folds']:
        fold=result['fold'];o=result['offline'];c=o['changes'];p=result['performance']
        table+=f"|第{fold+1}折(fold{fold})|{o['A']['normal']}/{o['A']['defect']}|{o['A']['FP']}/{o['A']['FN']}|{c['selected_initial_misses']}/{c['initial_misses']}|{len(c['recovered_images'])}/{len(c['recovered_objects'])}|{len(c['new_FP_images'])}|{o['B']['FP']}/{o['B']['FN']}|{p['A']['milliseconds_per_input']['mean']:.2f}/{p['B']['milliseconds_per_input']['mean']:.2f}|\n"
        aa=[r for r in result['runtime'] if r['arm']=='A'];bb=[r for r in result['runtime'] if r['arm']=='B']
        fmt=lambda rr:', '.join(f"{r['metrics']['FP']}/{r['metrics']['FN']}" for r in rr)
        runtime+=f"|fold{fold}|{fmt(aa)}|{fmt(bb)}|{[r['routing_symmetric_difference'] for r in bb]}|{[r['offline_final_alarm_differences'] for r in bb]}|\n"
    a=data['pooled_offline']['A'];b=data['pooled_offline']['B']
    misses=sum(r['offline']['changes']['initial_misses'] for r in data['folds']);selected=sum(r['offline']['changes']['selected_initial_misses'] for r in data['folds'])
    recovered=sum(len(r['offline']['changes']['recovered_images']) for r in data['folds']);objects=sum(len(r['offline']['changes']['recovered_objects']) for r in data['folds']);newfp=sum(len(r['offline']['changes']['new_FP_images']) for r in data['folds'])
    diagnostics=[]
    path=S/'analysis/selected_miss_crop_diagnostics.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:diagnostics=list(csv.DictReader(f))
    eligible=[r for r in diagnostics if r['GT_fraction_in_crop']!='']
    empty=sum(float(r['GT_fraction_in_crop'])==0 for r in eligible)
    half=sum(float(r['GT_fraction_in_crop'])>=.5 for r in eligible)
    vanished=sum(int(r['low_resampled_mask_pixels_ge128'])==0 for r in eligible)
    if b['FN']<a['FN'] and b['FP']<=a['FP']:
        conclusion='在这组固定开发划分中，追加复查减少漏检且没有增加总误报；仍需结合单折差异与实物数，不能据此证明跨零件普适性。'
    elif b['FN']<a['FN']:
        conclusion='三折汇总是减少漏检、增加误报的权衡；额外计算是否值得，需要给定漏检/误报的实际代价，不能仅按召回宣布全面提升。'
    else:
        conclusion='三折汇总没有显示减少漏检的收益，结合误报和额外计算，不支持把这条固定复查规则直接作为Ring的改进结论。'
    supp=data['same_session_fold0']['performance']
    return f'''# Ring 三折 GPU 开发对照与交接（2026-12-07）

完成后两折初检、448定位/裁块复核和每路径三次真实GPU测速，第一折历史结果保持冻结。输入代码提交bb3eb14，执行前冻结协议与数据哈希。用户已授权本轮完成后上传GitHub，并整理给Jemma和Codex的转发说明。

## 三折回答三个问题

下面的FP/FN与选图覆盖来自各折冻结离线表；时间来自同折现场GPU A/B各三次均值。若实时GPU的报警或路由发生变化，后表独立报告，不把两种口径混成一个工作点。

{table}
三折600张唯一留出图、60个实物，正常**310**张、缺陷**290**张。第三折含一个NG实物在所选视角的官方image_anomaly为0，因此其图片计为正常；不改用object_anomaly或剔除不可辨图来美化成绩。

1. **选图有没有选对？** 初检共漏{misses}张，其中{selected}张进入每折40张复查，另{misses-selected}张无法被这条流程救回。固定选图的理论最终漏检下限为{misses-selected}张。分折及各光照/实物见threefold_summary.csv、by_object.csv、by_illumination.csv。
2. **选中后有没有救回来？** 实际救回{recovered}张、涉及{objects}个独立实物，新增正常误报{newfp}张。这里“涉及实物”不等于新增整件检出；同一实物的十种光照强相关。配对路径、初检与复核分数、阈值在paired_600.csv和各折原始输出中。
3. **额外计算值不值？** {conclusion}逐折时间及峰值显存/分量见各fold_result.json；不只选最好一折或最好一次计时。

## 汇总比例（冻结离线表）

|路径|正常误报|缺陷漏检|召回|报警精确率|
|---|---:|---:|---:|---:|
|A 初检|{a['FP']}/310 = {a['FPR']:.2%}|{a['FN']}/290 = {a['FNR']:.2%}|{a['recall']:.2%}|{a['precision']:.2%}|
|B 追加复查|{b['FP']}/310 = {b['FPR']:.2%}|{b['FN']}/290 = {b['FNR']:.2%}|{b['recall']:.2%}|{b['precision']:.2%}|

各折阈值分别校准，合并的是各自报警计数；不直接混合三折分数当作统一阈值系统。

## GPU 实际重算是否一致

{runtime}
每个worker由PNG像素实际运行网络，重新计算分数/亮度/排名/候选框/复核。参考CSV和GT只用于测后验收。保存每次predictions.json、per_image.csv、timing.json、read_guard.json及comparison.json，出现差异按原样保留。三次重复仍是同一200图，不增加独立样本量。

## 选中漏检的裁块诊断

第一折历史测速来自12月6日，另两折来自12月7日；观察到明显会话耗时差异后，在新目录对完全冻结的第一折模型另测A/B各三次。第一折当日补测均值为{supp['A']['milliseconds_per_input']['mean']:.2f}/{supp['B']['milliseconds_per_input']['mean']:.2f}ms每图；原历史95.35/142.81ms原样保留，三折不能跨会话直接按绝对耗时排名。补测6次单列于same_session_fold0，不替换主表18次计时，不增加独立精度样本。原始模型权重/阈值与历史输出均核验未变。

全部模型、阈值、报警固定后，使用GPU B1保存的预测框/裁块窗口，才读取对应留出GT掩膜进行描述性诊断。{len(diagnostics)}张入选漏检中，{len(eligible)}张具有可分析窗口：{empty}张窗口完全未覆盖掩膜，{half}张覆盖至少一半GT像素；{vanished}张在按224→局部96重采样的二值掩膜中没有>=128的像素。详细面积、第一框与GT组件IoU、窗口覆盖率、重采样支持、分数阈值差见selected_miss_crop_diagnostics.csv。

这是几何/掩膜支持估计，不是对图像缺陷“清晰可见”的自动判定。窗口不覆盖时先检查候选定位；覆盖时仍不报警，应人工核对低分辨率信息及分类区分度。诊断没有反馈训练、阈值或选图规则；保留当前负例，下一轮需要新冻结协议与验证依据。

## 完整执行策略和数据隔离

- 从bb3eb14取得52,257字节脚本ZIP，SHA256 be433c5a7b57cc75a516ae8de29b5652e259a945282e7eee7dc51c7e3b1709cf；CRC和源码语法通过。原908MB输入ZIP使用既有同哈希副本（2ad1680c…fe0ac52），649项文件哈希再次全过。
- 原run_remaining.py按顺序执行fold1、fold2。各折32fit/8val/20held实物，320/80/200图，同实物10光照始终同角色；三折held互不重叠并覆盖60实物。新折独立从官方ImageNet初始化，不复用上一折训练权重；历史fold0不重训。未加入亮度增强，保持原脚本预处理及水平翻转训练。
- 初检固定骨干至layer3，在eval/no_grad下为全部图提特征。fit_head的特征索引受动态检查：梯度只用fit，内部评估只用val；35轮上限、AdamW lr0.0002、patience7、seed42。源码把全部标签装成tensor，但损失只索引fit；held特征/标签不参与梯度或选权重。权重按val AUROC/损失选择，初检阈值只按val balanced accuracy。
- 定位器448 FasterRCNN/ResNet18-FPN128，seed42、AdamW lr0.0002、batch2、12轮；每个新折315张有效fit图（排除5张detectable=False），1896步、3780次训练图访问。GT框只由fit可辨掩膜灰度>=128的八连通组件生成。所有BN在eval，冻结前缀与BN状态逐张量对照官方加载结果。
- 裁块头为固定ImageNet ResNet18的96px特征+LogisticRegression(C1/max_iter2000)，fit正框及同光照正常实物同位置，两尺度一起拟合；实际只用第一预测框的low裁块。阈值为val正常最高分，strict >，首次held复核前记录模型/头SHA及阈值。
- 每批200图，仅初检放行图按0.75分数秩+0.25中央暗度秩选40；初检OR复核，无法撤销原有误报。翻转held标签的路由反事实检查不改变选图。原图/权重硬链接复用，写入检查禁止修改它们；运行后校验原始输入、源码和旧fold0成果哈希。
- GPU A/B各三次新进程、AB/BA/AB，batch1、6CPU线程，先完整200图预热，再同步墙钟计时。OS缓存未清空，每次重新解码PNG；A200次，B240次+40定位，实际crop调用数逐次列出。读取守卫成本计入，GT/掩膜/参考分数拒读。
- 计时含读取/解码、预处理、传输、真实网络、分数回CPU、亮度、排序、复核到内存最终报警；模型加载/CUDA初始化/预热/写报告单列。均摊ms不是单张在线响应，B先等待整批初检，队列/最终可用时刻/P95另列；allocated/reserved为本进程PyTorch值，不是整卡占用。

## 证据边界与复跑

这是同600张已被项目观察的Ring开发图上的三折，不是新外部盲测。第一折初检来自提供方CPU训练，后两折本轮GPU训练，历史数值和设备差异如实保留。迁移的是流程/预算规则；本轮为Ring重新训练，不是Motor权重零样本迁移。ImageNet预训练来源已声明，无法凭本轮断言原预训练集合绝对无重合。

原代码与旧成果保持，旁路守卫和全部执行命令、退出码、每步损失、环境、源/权重/输出SHA留档。官方旧权重缺少BN计数键，核验通过与原构造一致的torchvision加载器恢复默认0，不修改模型。保存错误/失败记录，不以重跑挑好成绩。

完整结果包含两个新折initial/local/timing全部输出、模型、代码、划分和日志，shared/weights只存一份ImageNet；historical_fold0仅冻结轻量参考与哈希，第一折大模型仍在已发布ring-fold0-results-20261206。600原图/29掩膜继续沿用原输入包，案例图仅做事后查阅，按原数据条件使用。

独立新目录复跑：`python reproduce_ring_remaining.py --input-zip 原908MB输入ZIP --out 新目录`，按SHA/CRC核验后运行原始run_remaining.py。归档旧配置含运行时路径，异地应在新目录重建。详细文件/公开下载入口随发布说明提供。
'''

if __name__=='__main__':
    text=report_text();(S/'REPORT.md').write_text(text,encoding='utf-8');print('THREEFOLD_REPORT_WRITTEN',flush=True)
