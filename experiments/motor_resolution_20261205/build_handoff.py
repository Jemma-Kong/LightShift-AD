"""Build a local, reviewable handoff with six requested prediction files and evidence."""
import csv,html,json,shutil,subprocess,sys,zipfile,hashlib
from pathlib import Path
from importlib.metadata import version
from analyze_resolution import BASE,STUDY,OUT,read,write,save,sha
DEST=BASE.parent/'交接文件夹_20261205_Motor_224与448分辨率开发对照_仅本地'

def html_table(rows,columns):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(title)+'</th>' for key,title in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(key,'')))+'</td>' for key,title in columns)+'</tr>' for r in rows)+'</table></div>'

def main():
 DEST.mkdir(exist_ok=True);audit=json.loads((OUT/'final_audit.json').read_text(encoding='utf-8'));assert audit['all_six_runs_complete'];models=json.loads((OUT/'model_artifact_audit.json').read_text(encoding='utf-8'));assert len(models)==6
 combined=read(OUT/'combined_metrics.csv');folds=read(OUT/'fold_metrics.csv');trans=json.loads((OUT/'paired_transitions.json').read_text(encoding='utf-8'));diff=read(OUT/'paired_object_bootstrap.csv');protocol=json.loads((BASE/'protocol_frozen.json').read_text(encoding='utf-8'));status=json.loads((BASE/'run_status.json').read_text(encoding='utf-8'));a,b=combined
 paired=read(OUT/'all_paired_predictions.csv')
 def object_changes(change):
  groups={}
  for r in paired:
   if r['change']==change:groups.setdefault(r['object_name'],[]).append('I'+r['illumination'])
  return '；'.join(obj+'：'+','.join(lights) for obj,lights in sorted(groups.items())) or '无'
 def pct(r,key):return f"{float(r[key])*100:.2f}%"
 def count(key):return trans.get(key,0)
 lines=[
 'Motor 224 / 448 分辨率开发对照：本地交接',
 '',
 '本轮严格按收到的工作包执行：统一 ResNet18 图级二分类，224和448各三折；训练算法保持原 experiment.fit_head，不是CAE专家或PatchCore。本轮没有上传GitHub。',
 '',
 '你可以直接转发给Jemma的Codex：',
 f"已在原Motor GPU环境完成224/448各三折。每种尺寸都有600张互不重复的折外预测（正常300、缺陷300），两尺寸逐张对应且实物划分相同。224误报{a['fp']}、漏检{a['fn']}；448误报{b['fp']}、漏检{b['fn']}。448找回{count('recovered_defect')}张缺陷、额外漏掉{count('newly_missed_defect')}张；新增误报{count('new_false_alarm')}张、消除误报{count('resolved_false_alarm')}张。请按六份held_predictions.csv、逐图配对清单和run_metadata.json检查。这里是原训练集的交叉验证开发结果，不能直接与原测试集95%比较。",
 '',
 '划分和方法',
 '收到的开发标注共800行：原训练600、原验证200，没有原测试行；实际运行先筛出role=train，仅用其中600行。每个尺寸的三折覆盖同一60个实物、600图，每图恰好一次作为自己模型的折外样本。每折32个训练实物320图、8个内部验证实物80图、20个折外实物200图，三部分均按实物隔离，且正常/缺陷各半。内部验证由seed42、每类4个实物固定抽取。',
 '每折从官方ImageNet ResNet18重新初始化，未导入已在600张图上训练过的Motor权重；冻结stem到layer3，仅监督微调layer4+FC，BatchNorm运行统计固定。输入224或448，RGB、BILINEAR整图缩放、固定ImageNet归一化，冻结特征转FP16再供训练；训练水平翻转，BCE、AdamW lr2e-4、weight_decay1e-4、batch16、max35 epochs、patience7，seed42。只有输入分辨率改变，实物划分、初始化、训练和阈值规则相同；两尺寸不强制相同早停轮数。',
 '阈值只用各折内部验证80图选择：最大化平衡准确率，平局靠近0.5。在读取该折held模型分数前落盘冻结；未使用held标签选择阈值。交叉验证允许某个实物在其他折参与训练，但它的折外预测仅来自没有用它训练或选阈值的那一折模型。',
 '原包的run_resolution.py未改动。run_resolution_audited.py仅增加访问检查与元数据记录，调用的仍是同一个原始fit_head；没有更改优化器、损失、种子、早停或预测规则。原脚本缓存名train_validation_features.npy及cache_note不够精确：实际缓存包括600张原训练图中的训练/内部验证/折外图，使用固定ImageNet前缀eval前向计算，不对折外图拟合任何参数或统计量；元数据保留原cache_note并补充准确说明。',
 '',
 '三折合并指标（使用每张图所属折的内部验证阈值）',
 f"224：正常300、缺陷300；误报{a['fp']}（{pct(a,'fpr')}），漏检{a['fn']}（{pct(a,'fnr')}）；缺陷召回{pct(a,'recall')}，报警精确率{pct(a,'precision')}，平衡准确率{pct(a,'balanced_accuracy')}；折内AUROC三折均值{float(a['mean_within_fold_auroc']):.4f}。",
 f"448：正常300、缺陷300；误报{b['fp']}（{pct(b,'fpr')}），漏检{b['fn']}（{pct(b,'fnr')}）；缺陷召回{pct(b,'recall')}，报警精确率{pct(b,'precision')}，平衡准确率{pct(b,'balanced_accuracy')}；折内AUROC三折均值{float(b['mean_within_fold_auroc']):.4f}。",
 '当前配方下，448在合并操作点上少1张误报、但多5张漏检；不能把提高分辨率直接当成整体提升。448的折内AUROC均值略高，但三折表现不一致：折0改善、折1/2的平衡准确率下降。按实物配对bootstrap的召回差、误报率差、平衡准确率差95%区间均跨零，不能宣布任何一方稳健胜出。',
 '三折模型的分数尺度和阈值可以不同，因此以各折自己的阈值统计合并误报/漏检，AUROC优先报告各折及其均值；combined_metrics.csv里pooled AUROC只作描述性补充，不据此重新调阈值或选模型。报警精确率受类别比例影响；此处正常/缺陷1:1，不等于真实产线报警命中率。',
 '',
 '逐图变化定义',
 f"recovered_defects.csv：224漏掉、448检出，共{count('recovered_defect')}张。",
 f"newly_missed_defects.csv：224检出、448漏掉，共{count('newly_missed_defect')}张。",
 f"still_missed_defects.csv：两者都漏掉，共{count('still_missed_defect')}张。",
 f"new_false_alarms.csv：224正确判正常、448误报，共{count('new_false_alarm')}张。",
 f"resolved_false_alarms.csv：224误报、448正确判正常，共{count('resolved_false_alarm')}张。",
 '448找回的缺陷逐实物列出：'+object_changes('recovered_defect'),
 '448新漏掉的缺陷逐实物列出：'+object_changes('newly_missed_defect'),
 '本轮找回项没有孔洞图，新增漏检有10张孔洞图，来自3个孔洞实物；其中hole_1_003占7张。这个结果不支持“448一定能找回小孔洞”的假设；当前对照没有进一步诊断其因果来源，也未据此重训或调阈值挽救结果。',
 'all_paired_predictions.csv保留全部600图的两份分数、各自阈值、预测、实物、折号、照明、缺陷类型、detectable和原始框。breakdowns.csv按折、照明、缺陷类型、detectable及实物拆分。案例图按不同实物选取，不能替代完整清单。',
 '框为上游已有的boxes_xyxy，原图坐标、右下边界不含；只用于预测后的解释和案例展示，没有用于训练、裁剪模型输入或选模型。案例图红框是真值标注，不是模型产生的定位框。本轮完成的是图级分类分辨率对照。',
 f"detectable=False的缺陷图仍保留图级缺陷真值，共{audit['detectable_false_defects_kept']}张，未当作正常负样本；其结果在breakdowns.csv单列。",
 '',
 '审计和解释边界',
 '训练前逐张核对600张图的SHA256与历史数据溯源记录一致；全部角色、标签、实物和照明字段与原清单一致。六次GPU运行的图像访问守卫均记录：原验证/原测试原始图像读取0，fit/早停期间该折held特征读取0；每折600张原训练图的固定前缀缓存允许前向计算。',
 '核对六个训练head的train_rows/validation_rows与冻结划分完全相同；六个完整导出模型的冻结前缀逐张量等于官方ImageNet权重，layer4+FC逐张量等于各自训练head，且layer4有非零更新。原研究代码、清单、预训练权重和历史模型/结果的记录哈希保持不变。',
 '统计区间按正常/缺陷实物分层，配对重采样object_name 2000次，同实物10张照明图一起抽样。区间条件于当前三折已训练模型，不包含重新训练随机性。只有一个训练种子，且这是历史使用过的原训练图上的开发对照，不是新的独立盲测；不可直接横向比较原测试集95%，也没有给原验证/测试集增加一次最终评测。',
 '本轮是开发分辨率对照，不能单凭某一折或几个找回案例宣布448稳健优越。是否选448，应同时看漏检、误报、各折一致性和开发成本，再在预先确定的独立评测上确认；不根据本轮折外错误继续改阈值。公开ImageNet预训练明确使用，未声称能排除其全部上游原始图片重叠。',
 '',
 '执行记录与文件入口',
 '六份要求交回的文件：dev_224_fold0/held_predictions.csv、dev_224_fold1/held_predictions.csv、dev_224_fold2/held_predictions.csv、dev_448_fold0/held_predictions.csv、dev_448_fold1/held_predictions.csv、dev_448_fold2/held_predictions.csv。各目录另含validation_predictions.csv、run_metadata.json、threshold_frozen_before_held.json、access_audit.json、training/training.csv、training/head.pt和baseline_resnet18_full.pt。',
 '六份顶层dev_SIZE_foldN.log是完整训练日志，run_status.json记录退出码与墙钟耗时，protocol_frozen.json固定划分和哈希，analysis/final_audit.json及model_artifact_audit.json为最终检查。预检第一次曾错误假设包有1000条标注，按实际800条纠正后通过；未开始训练，原始报错保留在preflight_initial_assumption_error.log。六次正式GPU训练是否有错误以run_status及各日志为准，任何失败不应被隐藏或覆盖。',
 '完整模型交接ZIP包含六个训练head、六个完整模型、原脚本和原始fit_head/模型代码、必要ImageNet初始化权重、配置、日志、全部结果和案例。轻量包省略模型权重。两包都不重复装入原始图像或六份特征缓存，原图及缓存仍在本机工作目录。要重新训练，在一个新副本内准备原Motor数据后运行run_all.py；不要覆盖已有输出目录。',
 '本包用于既有完整Motor研究环境的续跑，不是包含全部历史成果和原始数据的独立环境镜像。复现流程为run_all.py，六次成功后运行analyze_resolution.py、check_model_artifacts.py、build_handoff.py；本地已有结果默认保留。原包六条直接命令见从这里开始.txt，审计包装命令见run_all.py，复跑必须指定新的输出目录。异地新副本中应保留收到的protocol_frozen.json为历史证据，再为本地路径另行冻结协议；不要覆盖或伪装原始协议。相同输入在不同GPU/库或数值批次下不保证概率逐位相同。',
 '',
 '本轮只保存在本地，没有向既有GitHub仓库、PR或Release上传任何新结果。'
 ]
 (DEST/'交接说明_方法结果与边界.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
 (DEST/'给Jemma的Codex_可直接转发.txt').write_text(lines[5]+'\n\n请先读实验报告.html、交接说明_方法结果与边界.txt，随后读取resolution_development_20261205/analysis/all_paired_predictions.csv及六份held_predictions.csv。当前包仅本地，GitHub上没有这一轮新结果。\n',encoding='utf-8-sig')
 # Copy inspectable visual assets into the handoff, preserving relative HTML references.
 shutil.copytree(OUT/'cases',DEST/'案例',dirs_exist_ok=True)
 summary=[]
 for r in combined:summary.append({'size':r['size'],'fp':r['fp']+'/300','fn':r['fn']+'/300','recall':pct(r,'recall'),'fpr':pct(r,'fpr'),'precision':pct(r,'precision'),'bac':pct(r,'balanced_accuracy'),'auc':f"{float(r['mean_within_fold_auroc']):.4f}"})
 foldtable=[]
 for r in folds:foldtable.append({**r,'recall':pct(r,'recall'),'fpr':pct(r,'fpr'),'auroc':f"{float(r['auroc']):.4f}"})
 casehtml=''.join('<figure><img loading="lazy" src="案例/'+html.escape(r['file'])+'"><figcaption>'+html.escape(r['change']+' — '+r['img_path'])+'</figcaption></figure>' for r in read(OUT/'cases/index.csv'))
 textblocks=''.join('<p>'+html.escape(line)+'</p>' if line else '<hr>' for line in lines)
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Motor 224与448三折开发对照</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1200px;margin:auto;padding:28px;background:#f5f7fa;color:#213044}h1,h2{line-height:1.4}table{border-collapse:collapse;width:100%;font-size:14px;background:white}td,th{padding:10px;border-bottom:1px solid #d9e0e9;text-align:left;white-space:nowrap}th{background:#e8eef5}.scroll{overflow-x:auto}p{white-space:pre-wrap}img{width:100%;height:auto}figure{margin:20px 0;background:white;padding:12px}.flag{padding:18px;background:#deedf5;border-left:5px solid #236f9b}hr{border:0;border-top:1px solid #dce3ea;margin:28px 0}</style><body><h1>Motor：224 / 448 分辨率开发对照</h1><p class="flag">仅原训练600图 · 实物隔离三折 · 两尺寸逐张配对 · 原验证/测试未参与本轮GPU运行 · 仅本地交付</p><h2>合并折外结果：正常300，缺陷300</h2>'''+html_table(summary,[('size','分辨率'),('fp','正常图误报'),('fn','缺陷漏检'),('recall','召回'),('fpr','误报率'),('precision','报警精确率'),('bac','平衡准确率'),('auc','三折平均AUROC')])+f'''<p>448找回{count('recovered_defect')}张缺陷，同时新漏掉{count('newly_missed_defect')}张；新增误报{count('new_false_alarm')}张，同时消除误报{count('resolved_false_alarm')}张。红框是已有真值，非模型定位输出。</p><h2>各折结果与阈值</h2>'''+html_table(foldtable,[('size','尺寸'),('fold','折号'),('fp','FP'),('fn','FN'),('recall','召回'),('fpr','误报率'),('auroc','AUROC'),('threshold','内部验证阈值'),('epochs_run','实际训练轮数')])+'''<h2>448 − 224：按实物配对重采样95%区间</h2>'''+html_table(diff,[('metric','指标'),('delta_448_minus_224','差值'),('ci_95_low','95%下限'),('ci_95_high','95%上限')])+'''<p>区间条件于当前三折模型，不包含重新训练随机性；不能与此前原测试95%直接比较。</p><h2>典型逐图变化</h2>'''+casehtml+'''<h2>完整交接说明</h2>'''+textblocks+'''</body></html>'''
 (DEST/'实验报告.html').write_text(page,encoding='utf-8')
 save(BASE/'environment.json',{'python':sys.version,'packages':{name:version(name) for name in ['torch','torchvision','numpy','scikit-learn','Pillow']},'gpu':__import__('torch').cuda.get_device_name(0),'wall_clock_seconds':status,'publication':'LOCAL ONLY'})
 print('RESOLUTION_LOCAL_REPORT_COMPLETE',flush=True)
 package()

def package():
 files={}
 def add(p,arc):
  if p.is_file():files[arc]=p
 for p in BASE.rglob('*'):
  if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.npy':continue
  add(p,str(p.relative_to(BASE.parent)).replace('\\','/'))
 for name in ['experiment.py','models.py','manifest_1000.csv','data_provenance.json','protocol.json','weights/resnet18-f37072fd.pth']:add(STUDY/name,'motor_unsup_20261205/'+name)
 for p in DEST.rglob('*'):
  if p.is_file() and p.suffix!='.zip' and p.name not in ['交接包校验.json','文件索引.csv']:add(p,str(p.relative_to(DEST)).replace('\\','/'))
 index=[{'archive_path':arc,'bytes':p.stat().st_size,'sha256':sha(p)} for arc,p in sorted(files.items())];write(DEST/'文件索引.csv',index);add(DEST/'文件索引.csv','文件索引.csv');checks=[]
 for name,include_weights in [('轻量交接_六折预测与代码.zip',False),('完整交接_六折模型代码结果.zip',True)]:
  selected=[(a,p) for a,p in sorted(files.items()) if include_weights or p.suffix not in ['.pt','.pth']];path=DEST/name;print('ZIP_START',name,len(selected),flush=True)
  with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
   for arc,p in selected:z.write(p,arc)
  with zipfile.ZipFile(path) as z:assert z.testzip() is None
  checks.append({'file':name,'bytes':path.stat().st_size,'sha256':sha(path),'entries':len(selected),'zip_crc_full_read_check':'passed','model_weights_included':include_weights,'raw_images_and_feature_caches_included':False})
 save(DEST/'交接包校验.json',checks);print('RESOLUTION_HANDOFF_COMPLETE',checks,flush=True)

if __name__=='__main__':main()
