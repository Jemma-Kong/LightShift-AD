"""Local handoff of original/random/hard RoI comparison with all failures and pairing."""
from pathlib import Path
import csv,html,json,shutil,sys,zipfile
from importlib.metadata import version
from analyze_roi import BASE,OUT,ARMS,load,save,write,sha
DEST=BASE.parent/'交接文件夹_20261206_Motor_困难负样本三折对照'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(rows,cols):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(v)+'</th>' for k,v in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k,v in cols)+'</tr>' for r in rows)+'</table></div>'
def main():
 DEST.mkdir(exist_ok=True);audit=load(OUT/'final_audit.json');assert audit['all_three_folds_complete'];totals=read(OUT/'combined_metrics.csv');changes=read(OUT/'paired_method_changes.csv');holes=read(OUT/'hole_specimens_10lights.csv');folds=[r for r in read(OUT/'fold_metrics.csv') if r['role']=='held'];byarm={r['arm']:r for r in totals};main_change=next(r for r in changes if r['comparison']=='hard_vs_random');protocol=load(BASE/'protocol_frozen.json')
 def pct(r,key):return f"{float(r[key])*100:.2f}%" if r.get(key) else '—'
 def line(arm):
  r=byarm[arm];return f"{arm}：误报{r['fp']}/300正常（{pct(r,'fpr')}），漏检{r['fn']}/300缺陷；召回{pct(r,'recall')}，报警精确率{pct(r,'precision')}；39张可辨识孔洞图中，整图检出{r['visible_hole_detected']}，成功定位{r['visible_hole_localized']}。"
 message='已完成困难负样本三折配对对照；每折原检测器分数、所有框/IoU和报警均先精确复现，再独立微调两组。'+''.join(line(a) for a in ARMS)+f"hard相对random新增定位{main_change['visible_hole_new_localized_images']}张、丢失定位{main_change['visible_hole_lost_localized_images']}张；净改善孔洞实物{main_change['net_improved_hole_objects']}个、净退步{main_change['net_worsened_hole_objects']}个。"
 lines=[
 'Motor困难负样本：原检测器／随机正常RoI／困难正常RoI三折对照','',message,'',
 '问题与受控策略',
 '本轮检验：让模型多看“长得像缺陷的正常区域”，能否减少高分误报，并保住真正的孔洞。最重要的对照是hard与random，而不是只和少训练三轮的original比较。实际误报数、漏检和定位都必须同时报告，不把分数降低本身当作改进。',
 '从上轮三个detector.pt分别初始化，同折三组共享原检测器的特征、FPN、RPN、RoI box_head、框回归和BN统计；仅更新roi_heads.box_predictor.cls_score的weight/bias（2×1024＋2，共2050个参数）。缓存的特征不传梯度，不是重新训练整套Faster R-CNN。',
 '每折仅使用自己的有效fit图，分别316/318/318；16个正常实物的160张照明照片全部参与，两微调组每张正常图均仅取一个RoI。困难组从同一批原模型RPN候选取旧cls_score缺陷概率最高的一个，随机组用random.Random(42)均匀抽一个；允许两者恰好取到同框。仅挖掘一次，不使用更新后的head重复挖掘。',
 '缺陷正样本是可辨识fit图的全部GT框所提取的RoI向量，两组逐字节相同；每折正样本向量264/257/277，正常负样本均160。标签顺序、原始head初始化、每轮批次顺序、AdamW lr1e-4默认weight_decay0.01、batch32、固定3轮均一致，每组每折42步。组间重新加载原head，不继承另一组权重或优化器状态。',
 '训练只用fit像素和fit标签/框；内部验证、held从未用于挖掘、微调或选训练轮数。不可辨识缺陷从fit排除，但验证/held仍保留图级真值；没有把它们当作正常负样本。每折正常对象数仅16，不应把160张同件多灯照片当成160个独立正常电机。','',
 '先验复现与数据隔离',
 '运行收到的compare_roi.py与detector_run.py，源文件未修改。审计包装器在original验证及held评估后比较前轮同fold同path的原始分数、全部预测框、框分数、IoU、报警和localized，要求精确一致；复现未过则阻止后续tune。正式三折均通过。',
 '实际输入清单与前轮逐字节／内容对齐，前轮三个detector.pt哈希与原审计一致。两微调组开始前检查head等于原head，正样本向量、标签顺序和batch哈希相同；每组更新后检查除cls_score之外全部参数和所有buffer逐字节未变，包含BN统计。所有原权重与前轮预测哈希保持不变。',
 '第一次自编审计包装器因Path和字符串拼接错误在复现读取阶段中断；尚未进入任何微调。已修复，原报错/部分输出完整保留于history/audit_path_join_fix，正式结果只来自顶层roi_fold0/1/2。没有因此更改收到的采样、训练或模型配方。','',
 '阈值、指标及公平比较',
 '每组分别使用同折内部验证40张正常图的最高整图分数冻结阈值，严格score>threshold报警；在held预测前落盘。这个规则保证验证正常零误报，但不保证held实际误报为零，也不保证不同组held实际FPR相同。表中直接列出真实FP，未使用held标签搜索“相同误报”的阈值。',
 '图像检出看最高预测框分数，localized要求至少一个超过阈值的预测框与任一真值框IoU≥0.5；不是全部孔洞都被定位，也不是mAP。39张可辨识孔洞图仅来自4个实物，应看改善是否跨实物，而不能只报图片净增加。GT在held预测后用于IoU统计，不作为模型推理输入。',
 '框回归参数冻结不意味着最终导出的框列表逐条相同：cls_score改变后，分数门限、排序和NMS可能改变留下的候选。完整候选输出、分数和IoU保留，未把这种输出变化误记为框回归权重更新。',
 *[line(a) for a in ARMS],
 f"hard相对random：FP {main_change['fp_before']}→{main_change['fp_after']}；找回缺陷{main_change['recovered_defects']}、新增漏检{main_change['newly_missed_defects']}；新增定位可辨识孔洞图{main_change['visible_hole_new_localized_images']}、丢失{main_change['visible_hole_lost_localized_images']}。新定位涉及{main_change['new_localization_objects']}个孔洞实物，定位丢失涉及{main_change['lost_localization_objects']}个；逐实物净改善{main_change['net_improved_hole_objects']}个、净退步{main_change['net_worsened_hole_objects']}个。",
 '如果只是误报减少但真缺陷更容易漏掉，结论应写为误报与漏检的权衡。如果两个微调组都改善而hard不胜random，不能把额外训练本身的收益归因于困难区域选择。actual FP不接近时，不宣称已满足等实际误报条件的优势。','',
 '不确定性与解释边界',
 '同600张原训练折外图，正常/缺陷各300；每张只由排除其所属实物的那折模型预测。原验证/测试图不参与本轮。held实物此前已被用来发现问题，本轮属于开发探索，不是新盲测。原始detector、random和hard的原始分数尺度可不同，优先报告各折AUROC及其均值、各折自己的阈值对应的合并混淆计数；pooled AUROC仅描述性补充。',
 '按正常／缺陷实物分层，配对重采样1000次，同实物十灯照片一起抽样。区间条件于这些固定模型，不包含重新训练随机性；孔洞只有4个独立实物，不能按39张独立样本声称可靠泛化。报警精确率也受开发集1:1比例影响，不等于产线精确率。',
 '没有为了美化成绩按held重调阈值、继续训练或重新选样本，也未对原最终验证/测试增加评估。公开ImageNet预训练已声明；数据访问审计不等于证明全部上游图片绝无重叠。','',
 '定位、代码和模型交接',
 'analysis/combined_metrics.csv与fold_metrics.csv给出三组完整成绩；paired_method_changes.csv优先看hard_vs_random；hole_specimens_10lights.csv、hole_per_light.csv与hole_localization_changes.csv给出各孔洞实物及全部新命中/丢失；paired_predictions_600.csv保留全部分数、阈值、框、IoU和判断。',
 'mining_score_summary.csv汇总训练正常图选中RoI的原始缺陷概率（中位数、最大值、超过0.5的数量）。这里“困难”是同图候选中的相对最高分，不保证达到高的绝对分数；其分数不是最终回归/NMS后框的分数，不能直接套用held整图阈值。',
 '每个roi_foldN保留原始original/random/hard_validation.json、original/random/hard_held.json、mining.json、summary.csv、两个training.csv和两个cls_score.pt。paired_training_audit.json证明配对条件，original_*_reproduction.json证明原模型复现。所有日志与首个失败尝试均保留。',
 '微调权重只保存分类层增量。还原模型：先用detector_run.detector()构造模型，再load前轮同fold detector.pt，然后把random/hard_cls_score.pt中的state_dict载入model.roi_heads.box_predictor.cls_score，eval后用图像推理。前轮完整模型下载：https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-localization-448-20261206 。使用所记录的源checkpoint SHA，不能跨折混用。',
 '完整包和轻量包均不重复装入前轮三个大模型或原始图片；微调head很小，随包保留。复跑需既有完整Motor数据、前轮det_fold0/1/2的detector.pt、val.json/held.json/thresholds.json，按收到的运行说明运行新输出目录；run_all.py保留已完成输出，不覆盖证据。环境为Python3.12.13，torch2.11.0+cu130、torchvision0.26.0+cu130、RTX5070 Laptop8GB。',
 '本轮先作为本地GPU回传，未自动发布到GitHub。'
 ]
 (DEST/'交接说明_执行策略与完整结果.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig');(DEST/'给Jemma的Codex_可直接转发.txt').write_text(message+'\n\n先看hard_vs_random的实际FP与定位变化，再看与original的差别；请保留原验证/测试不动，不按held误差重调阈值。全部三组原始输出及六个分类层权重随包，前轮大模型以SHA引用。本轮尚未自动上传。\n',encoding='utf-8-sig')
 shutil.copytree(OUT/'cases',DEST/'案例',dirs_exist_ok=True)
 formatted=[{**r,'recall':pct(r,'recall'),'fpr':pct(r,'fpr'),'precision':pct(r,'precision')} for r in totals];casehtml=''.join('<figure><img loading="lazy" src="案例/'+html.escape(r['file'])+'"><figcaption>'+html.escape(r['img_path']+' — '+r['change'])+'</figcaption></figure>' for r in read(OUT/'cases/index.csv'))
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Motor困难负样本三折对照</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1400px;margin:auto;padding:28px;background:#f6f8fa;color:#213044}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce3eb;text-align:left;white-space:nowrap}th{background:#e6eef5}p{white-space:pre-wrap}img{width:100%;height:auto}figure{margin:20px 0;background:white;padding:12px}.flag{padding:18px;background:#deedf5;border-left:5px solid #236f9b}h1,h2{line-height:1.4}</style><body><h1>Motor：困难负样本是否优于随机正常区域？</h1><p class="flag">原检测器精确复现 · 相同正样本/正常图/初始化/批次/步数 · 只更新2050个分类层参数 · 验证正常最大分定阈值 · 原验证/测试未参与 · 本地交接</p><h2>600张折外图，正常/缺陷各300</h2>'''+table(formatted,[('arm','组别'),('fp','误报/300正常'),('fn','漏检/300缺陷'),('recall','召回'),('fpr','误报率'),('precision','精确率'),('visible_hole_detected','39可辨识孔洞检出'),('visible_hole_localized','39图定位成功')])+'''<h2>优先比较困难与随机：新增命中和损失都保留</h2>'''+table(changes,[('comparison','对照'),('fp_before','原FP'),('fp_after','新FP'),('recovered_defects','找回缺陷'),('newly_missed_defects','新增漏检'),('visible_hole_new_localized_images','新增孔洞定位'),('visible_hole_lost_localized_images','丢失孔洞定位'),('net_improved_hole_objects','净改善实物'),('net_worsened_hole_objects','净退步实物')])+'''<h2>四个孔洞实物：十灯图与可辨识图</h2>'''+table(holes,[('object_name','实物'),('visible_images','可辨识图')]+[(a+'_detected_all',a+'检出/10') for a in ARMS]+[(a+'_localized_visible',a+'可辨识定位') for a in ARMS])+'''<h2>每折完整成绩</h2>'''+table(folds,[('fold','折号'),('arm','组别'),('fp','FP'),('fn','FN'),('recall','召回'),('auroc','AUROC')])+'''<h2>原模型／随机／困难真实预测：红真值，绿报警框</h2>'''+casehtml+'''<h2>执行策略、失败尝试和解释边界</h2>'''+''.join('<p>'+html.escape(s)+'</p>' if s else '<hr>' for s in lines)+'''</body></html>'''
 (DEST/'实验报告.html').write_text(page,encoding='utf-8');save(BASE/'environment.json',{'python':sys.version,'packages':{n:version(n) for n in ['torch','torchvision','numpy','scikit-learn','Pillow']},'gpu':__import__('torch').cuda.get_device_name(0),'run_status':load(BASE/'run_status.json')});print('ROI_LOCAL_REPORT_COMPLETE',message,flush=True);package()
def package():
 files={}
 for p in BASE.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:files['hard_negative_20261206/'+str(p.relative_to(BASE)).replace('\\','/')]=p
 for p in DEST.rglob('*'):
  if p.is_file() and p.suffix!='.zip' and p.name not in ['文件索引.csv','ZIP校验.json']:files[str(p.relative_to(DEST)).replace('\\','/')]=p
 write(DEST/'文件索引.csv',[{'archive_path':arc,'bytes':p.stat().st_size,'sha256':sha(p)} for arc,p in sorted(files.items())]);files['文件索引.csv']=DEST/'文件索引.csv';records=[]
 # Head checkpoints are only~9KB each, so both review and complete package retain them.
 for name in ['完整交接_困难负样本三折代码结果.zip']:
  path=DEST/name
  with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   for arc,p in sorted(files.items()):z.write(p,arc)
  with zipfile.ZipFile(path) as z:assert z.testzip() is None
  records.append({'file':name,'bytes':path.stat().st_size,'sha256':sha(path),'entries':len(files),'zip_crc_read_check':'passed','fine_tuned_cls_heads_included':True,'previous_full_detectors_and_raw_images_included':False})
 save(DEST/'ZIP校验.json',records);print('ROI_HANDOFF_COMPLETE',records,flush=True)
if __name__=='__main__':main()
