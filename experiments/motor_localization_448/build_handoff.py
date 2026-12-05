"""Local delivery of three unmodified detector runs, full predictions and limitations."""
from pathlib import Path
import html,json,shutil,sys,zipfile
from importlib.metadata import version
from analyze_localization import BASE,OUT,STUDY,load,save,sha,write
DEST=BASE.parent/'交接文件夹_20261206_Motor_448孔洞定位三折'
def read(p):
 import csv
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(rows,columns):
 def cell(v):
  if v is None or v=='':return '—'
  return f'{v:.4f}' if isinstance(v,float) else str(v)
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(title)+'</th>' for key,title in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(cell(r.get(key)))+'</td>' for key,title in columns)+'</tr>' for r in rows)+'</table></div>'
def main():
 DEST.mkdir(exist_ok=True);audit=load(OUT/'final_audit.json');assert audit['three_folds_complete'];totals=read(OUT/'combined_metrics.csv');folds=[r for r in read(OUT/'fold_metrics.csv') if r['role']=='held'];holes=read(OUT/'hole_specimens_10lights.csv');trans=load(OUT/'paired_transitions.json');loc=load(OUT/'localization_summary.json');a,b=totals;protocol=load(BASE/'protocol_frozen.json')
 def pct(r,key):return f"{float(r[key])*100:.2f}%" if r.get(key) else '—'
 def count(k):return trans.get(k,0)
 message=f"已完成提交23da918的448定位三折，原脚本/固定12轮配方不改。600张折外图中正常300、缺陷300；同验证正常最高分阈值下，448分类器FP{a['fp']}/FN{a['fn']}，Faster R-CNN检测器FP{b['fp']}/FN{b['fn']}。检测器找回{count('recovered_defect')}张、新漏{count('newly_missed_defect')}张，新增误报{count('new_false_alarm')}张、消除误报{count('resolved_false_alarm')}张。可辨识孔洞图{loc['visible_hole_images']}张，检测器报警检出{loc['visible_hole_detector_detected']}，其中{loc['visible_hole_detector_localized']}张有报警框IoU≥0.5。详见三份held.json/val.json/thresholds.json、逐步训练记录、每孔洞实物十灯表和独立IoU复算。"
 lines=[
 'Motor 448孔洞定位：三折GPU执行交接（2026-12-06）','',message,'',
 '接收与执行范围',
 '用户给出Jemma的截图后，从LightShift-AD分支experiments/motor-localization-448、提交23da918取得detector_run.py、fold0/1/2.json和工作包。Git版与ZIP版清单逐字节一致；脚本/说明在BOM或换行规范化后文本一致，实际执行Git提交中的原脚本，文件哈希及差别均记录在received_source.json/zip_git_comparison.json。',
 '这次比较448分类器与位置监督检测器的整套方法。不是重跑224/448，也不是CAE分组专家或PatchCore的新成绩。工作包要求的三份held.json、val.json、thresholds.json和运行日志均保留，三份detector.pt在完整包中。结果先保存在本地，本轮没有自动上传GitHub。','',
 '固定协议与相同误报预算',
 '只用旧Motor原训练集60个实物600图。每折320张实际分类器训练ID、80张内部验证、200张折外图；正常/缺陷各半，实物互斥。三折对原训练600图逐张覆盖一次，原验证/测试图不参与。所有split、框、可辨识标记与此前记录核对；baseline字段与上轮448的实际验证/折外概率逐张完全相同。',
 '分类器没有重训，但本轮重新按各折内部验证40张正常图最高分定阈值，严格大于才报警：其折外合计FP2/FN16，不是上一轮使用验证平衡准确率阈值时的FP2/FN19。检测器使用同一阈值选择原则，各自取自己分数的正常验证最大值；验证零误报不保证折外零误报或两模型折外实际误报完全相同。',
 '检测器：ImageNet ResNet18骨干，新增随机初始化128通道FPN、RPN、ROI头，Faster R-CNN二类。锚框8/16/32/64/128，比例0.5/1/2；448输入，原图1024坐标由框架内部缩放并映射回原坐标。只训练ResNet layer4和FPN/RPN/ROI，早期骨干冻结，所有BN运行统计冻结；固定12轮，batch2，无数据增广，AdamW lr0.0002，使用原代码默认weight_decay0.01，seed42。未加载COCO检测器权重。',
 '不可辨识缺陷（detectable=False）从检测训练排除；三折有效训练图分别316/318/318，原分类器每折训练320张。正常图为空框，不把不可辨识缺陷当作正常负样本。验证、折外保留所有图级标签，False缺陷单列。两方法的架构、监督信息、有效训练样本和训练预算不同，这不是只改变“位置监督”一个因素的消融。',
 '先用单独进程做随机合成正负样本的CUDA前向、反向、ROIAlign及NMS检查，未读取真实图像；合成模型没有保存或用于正式三折初始化。正式训练使用新模型、重新seed42。审计包装器只记录图像访问、损失分量及冻结状态，没有更改源网络/优化器/12轮设置或根据成绩选择checkpoint。','',
 '图像检出与定位是两件事',
 'detector_alarm只看整图最高预测框分数是否超过冻结阈值；localized要求至少一个超过阈值的框，与任一已有真值框IoU≥0.5。预测时网络只接收图像；样本中的GT框用于训练阶段的位置监督，以及预测后的IoU统计，折外GT没有送进模型推理。',
 'localized是每张图至少命中一个真值框，不代表该图全部孔洞/全部框都被覆盖，也不是mAP。分类器不输出框，不能把其图像检出数当作定位成功数。框的原始坐标、所有预测框/分数/IoU、各自阈值保留在held.json和配对CSV。案例红框是真值，绿框是超过冻结阈值的实际预测框。','',
 '完整结果入口',
 f"448分类器：FP{a['fp']}/300正常（{pct(a,'fpr')}），FN{a['fn']}/300缺陷；召回{pct(a,'recall')}、报警精确率{pct(a,'precision')}、平衡准确率{pct(a,'balanced_accuracy')}。",
 f"448检测器：FP{b['fp']}/300正常（{pct(b,'fpr')}），FN{b['fn']}/300缺陷；召回{pct(b,'recall')}、报警精确率{pct(b,'precision')}、平衡准确率{pct(b,'balanced_accuracy')}。",
 f"四个孔洞实物共{loc['hole_images']}张十灯图，其中可辨识{loc['visible_hole_images']}张。可辨识图中分类器检出{loc['visible_hole_baseline_detected']}、检测器检出{loc['visible_hole_detector_detected']}、检测器成功定位{loc['visible_hole_detector_localized']}。精确逐实物结果在hole_specimens_10lights.csv，不能将同件十灯看作十个独立实物。",
 '分类正确但没有IoU命中的报警仍不能称为成功孔洞定位；模型在其他部位报警也可能造成整图真阳性。请同时看孔洞逐灯明细、上阈值框和IoU，保留误报、漏检及定位失败案例。',
 'combined_metrics.csv为600图合并混淆计数，各折自己的阈值保留；mean_within_fold_auroc优先于不同折模型混合概率的pooled AUROC。仅3折、一个训练种子，不依折外成绩重选模型/阈值。精确率基于正常/缺陷1:1的开发构成，不等于产线报警命中率。',
 'paired_predictions_600.csv包含全部配对分数及框；recovered_defects/newly_missed_defects/new_false_alarms/resolved_false_alarms逐图列出相对分类器的变化，breakdowns按照明、缺陷类型、可辨识性和实物分组。按正常/缺陷实物分层配对bootstrap1000次，区间条件于三折固定模型，不包括重新训练随机性。孔洞只有四个独立实物；hole_1_003是旧训练集中唯一hole_1实物，其折外模型无同亚型训练实物，不把这一限制直接当作已证明的错误原因。','',
 '数据隔离与执行审计',
 '全部600张原训练图的SHA256与旧溯源记录一致；每折有效fit、内部验证和held路径严格按提供清单守卫，禁止原验证/测试图像、禁止fit读取本折val/held、禁止被排除的不可辨识fit图。每折在第一次held预测前检查thresholds.json确由内部验证正常最大分生成。固定12轮完成后才评估验证和折外，没有早停选型或折外驱动重训。',
 '每步记录分类、框回归、RPN目标性和RPN回归损失，完整训练步数分别1896/1908/1908。记录所有冻结前缀参数与所有BN运行统计训练前后逐张量相同；记录checkpoint SHA256。独立Python复算全部输出IoU和localized标记及混淆计数。旧448概率、源研究代码/权重/清单哈希保持不变。',
 '本轮审计能排除记录范围内的split和数据访问混用，不能证明所有上游ImageNet原始图与工业数据绝无重叠。这里仍是历史使用过的原训练图上的开发实验，不是外部盲测，也没有本轮新评测原验证/测试集。','',
 '目录与复现',
 'det_fold0/1/2各含原始held.json、val.json、thresholds.json、detector.pt、逐步training_steps.csv、run_configuration.json、threshold_freeze_audit.json和access_and_parameter_audit.json；顶层det_foldN.log/run_all.log/run_status.json保留实际运行情况。分析与报告在analysis及本交接目录。',
 '在上次完整Motor环境中按收到的从这里开始.txt运行三条原始命令，或在新输出目录使用detector_audited.py。现有输出不覆盖；run_all.py已完成的目录只保留跳过。依赖既有data/Motor、官方resnet18-f37072fd.pth以及上一轮448结果用于划分和分数核对。精确包版本见environment.json；GPU为RTX5070 Laptop 8GB。',
 '轻量ZIP含报告、案例、全部代码/配置/清单、三份held/val/threshold和训练日志，不含权重；完整ZIP另含三份detector.pt。原始图像、旧训练缓存、历史其他实验成果不重复打包；本轮没有调用其他数据集或执行项目问题记录中的其他待办。'
 ]
 (DEST/'交接说明_方法结果与审计.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig');(DEST/'给Jemma的Codex_可直接转发.txt').write_text(message+'\n\n先读实验报告.html；再看analysis/hole_specimens_10lights.csv和paired_predictions_600.csv，三份原始held.json/val.json/thresholds.json均随包交回。结果为本地执行，尚未自动上传仓库。\n',encoding='utf-8-sig')
 shutil.copytree(OUT/'cases',DEST/'案例',dirs_exist_ok=True)
 cols=[('model','方法'),('fp','FP/300正常'),('fn','FN/300缺陷'),('recall','召回'),('fpr','误报率'),('precision','报警精确率'),('balanced_accuracy','平衡准确率')]
 def formatted(rows):
  return [{**r,**{k:pct(r,k) for k in ['recall','fpr','precision','balanced_accuracy']}} for r in rows]
 casehtml=''.join('<figure><img loading="lazy" src="案例/'+html.escape(r['file'])+'"><figcaption>'+html.escape(r['img_path']+' — '+r['change'])+'</figcaption></figure>' for r in read(OUT/'cases/index.csv'))
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Motor448孔洞定位三折GPU交接</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1200px;margin:auto;padding:28px;background:#f6f8fa;color:#213044}h1,h2{line-height:1.4}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white}td,th{padding:10px;border-bottom:1px solid #dce3eb;text-align:left;white-space:nowrap}th{background:#e7eef5}p{white-space:pre-wrap}img{width:100%;height:auto}figure{margin:20px 0;background:white;padding:12px}.flag{padding:18px;background:#dfedf5;border-left:5px solid #236f9b}</style><body><h1>Motor448：分类器与框监督检测器</h1><p class="flag">固定三折 · 同600张折外图 · 内验证正常最高分阈值 · 原验证/测试未参与 · 仅本地交接</p><h2>同一阈值选择原则下的实际折外表现</h2>'''+table(formatted(totals),cols)+'''<h2>逐折保留成绩</h2>'''+table(formatted(folds),[('fold','折号')]+cols)+'''<h2>每个孔洞实物：十种真实照明</h2>'''+table(holes,[('object_name','孔洞实物'),('fold','折号'),('images','总图'),('visible_images','可辨识图'),('baseline_detected_10_lights','分类检出/10'),('detector_detected_10_lights','检测器检出/10'),('detector_detected_visible','可辨识图检出'),('detector_localized_visible_iou05','可辨识图定位IoU≥0.5')])+'''<p>图像报警与定位分别统计；localized只要求命中任一真值框，不能解释为全部孔洞已定位。</p><h2>配对实物bootstrap区间</h2>'''+table(read(OUT/'paired_object_bootstrap.csv'),[('metric','指标'),('detector_minus_baseline','检测器−分类器'),('ci95_low','95%下限'),('ci95_high','95%上限')])+'''<h2>真实预测案例：红色真值，绿色报警预测框</h2>'''+casehtml+'''<h2>完整执行与边界说明</h2>'''+''.join('<p>'+html.escape(line)+'</p>' if line else '<hr>' for line in lines)+'''</body></html>'''
 marker='<h2>每个孔洞实物：十种真实照明</h2>'
 page=page.replace(marker,'<h2>各折内验证正常最高分冻结阈值</h2>'+table(read(OUT/'thresholds_by_fold.csv'),[('fold','折号'),('baseline_threshold','分类器阈值'),('detector_threshold','检测器阈值'),('normal_validation_images','正常验证图数')])+'<p>正常验证最高分规则会受少数高分正常图影响；实际折外误报与漏检均原样报告。分数分布详见score_distributions.csv，本轮没有重新调整报警线。</p>'+marker)
 (DEST/'实验报告.html').write_text(page,encoding='utf-8');save(BASE/'environment.json',{'python':sys.version,'packages':{k:version(k) for k in ['torch','torchvision','numpy','scikit-learn','Pillow']},'gpu':__import__('torch').cuda.get_device_name(0),'run_status':load(BASE/'run_status.json')})
 print('LOCALIZATION_REPORT_READY',message,flush=True);package()

def package():
 files={}
 for p in BASE.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.npy']:files['localization_448_20261206/'+str(p.relative_to(BASE)).replace('\\','/')]=p
 for p in DEST.rglob('*'):
  if p.is_file() and p.suffix!='.zip' and p.name not in ['文件索引.csv','ZIP校验.json']:files[str(p.relative_to(DEST)).replace('\\','/')]=p
 index=[{'archive_path':arc,'bytes':p.stat().st_size,'sha256':sha(p)} for arc,p in sorted(files.items())];write(DEST/'文件索引.csv',index);files['文件索引.csv']=DEST/'文件索引.csv';records=[]
 for name,models in [('轻量交接_三折定位代码结果.zip',False),('完整交接_三折定位模型代码结果.zip',True)]:
  path=DEST/name;selected=[(arc,p) for arc,p in sorted(files.items()) if models or p.suffix not in ['.pt','.pth']];print('LOCALIZATION_ZIP_START',name,len(selected),flush=True)
  with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
   for arc,p in selected:z.write(p,arc)
  with zipfile.ZipFile(path) as z:assert z.testzip() is None
  records.append({'name':name,'bytes':path.stat().st_size,'sha256':sha(path),'files':len(selected),'zip_crc_read_check':'passed','model_checkpoints_included':models,'raw_images_included':False})
 save(DEST/'ZIP校验.json',records);print('LOCALIZATION_HANDOFF_COMPLETE',records,flush=True)
if __name__=='__main__':main()
