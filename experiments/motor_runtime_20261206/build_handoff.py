"""Readable local timing handoff: full raw runs, chain deviations and source, no large models."""
from pathlib import Path
import html,json,shutil,zipfile
from importlib.metadata import version
from analyze_runtime import BASE,ROOT,OUT,load,read,save,write,sha
DEST=ROOT/'交接文件夹_20261206_Motor_端到端测速'
def table(rows,columns):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for key,label in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(key,'')))+'</td>' for key,label in columns)+'</tr>' for r in rows)+'</table></div>'
def main():
 DEST.mkdir(exist_ok=True);audit=load(OUT/'final_audit.json');assert audit['all_18_jobs_success'];overall=read(OUT/'overall_timing_and_accuracy.csv');folds=read(OUT/'per_fold_timing_summary.csv');accuracy=read(OUT/'accuracy_by_job.csv');a,b=overall;rebuild=load(BASE/'crop_rebuild_timing.json');ratio=float(b['ms_per_image'])/float(a['ms_per_image']);added=float(b['ms_per_image'])-float(a['ms_per_image']);raw=read(OUT/'all_timing_repeats.csv')
 message=f"已完成37b776d的真实GPU端到端测速：三折每路径各3次，batch1，A/B交替且每次独立进程，只加载该路径所需模型。A仅224初检平均{float(a['ms_per_image']):.2f}毫秒/张、{float(a['throughput_ips']):.2f}张/秒、峰值allocated显存{float(a['peak_allocated_mib_max']):.2f}MiB；B追加20%局部复查平均{float(b['ms_per_image']):.2f}毫秒/张、{float(b['throughput_ips']):.2f}张/秒、峰值{float(b['peak_allocated_mib_max']):.2f}MiB，时间约为A的{ratio:.3f}倍。600张开发图（正常/缺陷各300）A误报{a['fp']}漏检{a['fn']}，B误报{b['fp']}漏检{b['fn']}。每批200张均实际选40张并运行448检测器，low裁块网络按有候选的实际数量调用。"
 lines=[
 'Motor端到端GPU测速：224初检与20%低分辨率局部复查','',message,'',
 '本轮问题与执行范围',
 '按截图从LightShift-AD分支experiments/motor-runtime-handoff、源提交37b776d取得任务书、run_crops.py、三折清单和冻结参考。交接中没有GPU测速入口，本轮实现真实像素推理、选择、定位及low裁块复查。没有使用参考分数/框替代计时计算。已有开发成绩仅用于核对链路，本轮不是新独立精度验证，也没有训练新的全局分类器或定位器。',
 'A：读原始PNG、解码RGB、224预处理、GPU原分类器推理，保留layer3后的FP16往返边界，按checkpoint冻结阈值输出报警。B：重新实际运行同样初检；只给放行图计算原图中央半宽半高区域的灰度均值，批内用初检分数升序平均并列秩及负亮度升序平均并列秩，优先级0.75×分数秩＋0.25×暗度秩；降序、路径升序破同分，取40张。',
 'B在选中图上实际运行原448 Faster R-CNN，取其第一个预测框（不要求超过旧检测器报警阈值），框已映射回原图坐标；按收到pair函数的相同几何，从整图缩至224的图上裁成96输入，只运行low裁块网络。无候选时沿用初检，复查阳性只能追加报警，不能撤销已有报警。未运行高分辨率original裁块编码器分支。',
 '复查网络为冻结官方ImageNet ResNet18全局池化512维特征与CPU float64 sigmoid线性头。按收到run_crops.py在CPU重建：fit可辨识缺陷GT框和同光照、同位置的fit正常图，训练共享low/original两尺度特征的一个LogisticRegression头。训练用两尺度，实际测速只用low；内部验证正常裁块最高分定阈值，held不拟合或校准。',
 f"独立计时的CPU重建总脚本耗时{rebuild['total_in_script_seconds']:.3f}秒，其中导入{rebuild['module_import_seconds']:.3f}秒、实际重建函数{rebuild['rebuild_function_seconds']:.3f}秒；包括模型读取、训练特征/拟合、验证与参考输出，不算入GPU推理时间。此前无计时的正确性重建也保留。",'',
 '计时协议与缓存',
 '同机、同路径顺序、batch1。每折顺序A1/B1/B2/A2/A3/B3，共18次；每次为全新进程，只加载A的一个分类器，或B的分类器＋检测器＋crop网络和线性头。模型全部eval，CUDA同步，用perf_counter墙钟计时。每次先执行同路径一整批200张作预热，再实测一整批，预热不计入正式结果。3次重复是同一批图，不是新1800张独立数据。',
 'OS文件缓存未清空，属于热文件系统测试；没有缓存解码后的图像或张量。A每次200次PNG打开/解码；B初检200次，复查40张重新打开/解码，同一复查图的原RGB供检测器及裁块共用。正常灰度统计在初次解码后完成。重复读图开销计入B的端到端结果。',
 '正式主计时从首次PNG读取到内存中最终报警对象全部生成，含读/解码、预处理、传输、真实GPU网络、分数回CPU、灰度、批次排序、复查；不含写CSV/JSON报告。CUDA上下文初始化、模型文件读取/构建/搬GPU、预热和整个worker进程wall均另列，避免拿冷启动或头训练混入热态推理。',
 '峰值为预热后reset_peak_memory_stats再测得的本进程torch.cuda.max_memory_allocated，包含驻留模型及推理峰值；另报max_memory_reserved。不是nvidia-smi整卡用量，也不包含浏览器/系统显示等其他进程显存。硬件/驱动信息见analysis/hardware.json。',
 '这是批次选图：B要先完成200张初检再排序，放行图是否复查依赖全批数据。per_image.csv分别记录初检时间、排序后的排队等待、复查计算和最终判定可用时刻。P95计算时间含预处理/传输/网络及分数回传，不是在线单图响应时间；批内最终判定时刻假定200张在批开始均可用，也不等于实际相机到达模型。','',
 '数值与参考验收',
 '原224 CSV逐字节等于前轮实际held_predictions，清单与先前实际划分相同；三个full224模型、三个原检测器及ImageNet权重通过固定SHA引用。worker只获得图像路径和模型配置，不读取fold GT、initial224或reference CSV/JSON；Python读取守卫会阻止这些参考输入进入worker。所有参考与真值只在测速后分析。',
 f"CPU重建相对交接参考的low概率最大差{load(BASE/'protocol_frozen.json')['cpu_rebuild_max_low_score_difference']:.9f}，CPU最终报警差{load(BASE/'protocol_frozen.json')['cpu_rebuild_final_alarm_differences']}。正式crop阈值来自独立CPU重建后的内部验证正常最大分，先冻结再测速，未用held校正。参考阈值及重建差别在cpu_rebuild_threshold_deviations.csv逐折列出。",
 '试跑对齐了CHW连续输入和FP16边界，但batch1初检仍与原batch16前缀／batch32分类头存在数值差。首折试跑中分差最大的两个样本，离线重复同一张图恢复16/32计算批次后参考概率精确复现；正式测速不采用这种补批，始终batch1。这个诊断支持批大小数值路径的影响，不能凭两个样本声称已解释所有偏差。',
 f"全体正式测量初检概率相对参考的最大绝对差为{load(OUT/'numeric_deviation_summary.json')['max_abs_initial_score_delta']:.9f}，实际low概率相对重建CPU概率的最大差为{load(OUT/'numeric_deviation_summary.json')['max_abs_gpu_vs_rebuilt_cpu_low_delta']:.9f}；分数不逐位一致，最终报警则逐张一致。首折两张正常图交换复查资格：把同一批实测灰度固定、仅在离线诊断中恢复冻结初检分数后，三折复查名单均与参考匹配。该替换仅用于route_drift_probe归因，不进入计时路径。",
 f"18次测量中，逐图初检报警参考差{audit['initial_alarm_reference_differences']}条，最终报警参考差{audit['final_alarm_reference_differences']}条，复查名单参考变化{audit['review_membership_reference_differences']}条，实际选中图第一候选框几何参考差{audit['selected_candidate_geometry_reference_differences']}条；这些是跨重复的记录数，不能当不同样本数。逐条路径、分差与判断在reference_deviations_all.csv，报警或路由差另列。",
 f"与第一次测量相比，重复间最终报警变化{audit['repeat_final_decision_differences']}条，复查名单变化{audit['repeat_route_differences']}条。A/B精度汇总只取每折repeat1的600张唯一图，其余重复用于性能波动和决策稳定性核验，不重复累计TP/FP。",'',
 '同机结果',
 f"A：200张整批平均{float(a['batch_seconds_mean']):.3f}秒，批间标准差{float(a['batch_seconds_sd']):.3f}秒；均摊{float(a['ms_per_image']):.3f}毫秒/张，吞吐{float(a['throughput_ips']):.3f}张/秒；所有重复最大allocated {float(a['peak_allocated_mib_max']):.3f}MiB、最大reserved {float(a['peak_reserved_mib_max']):.3f}MiB。",
 f"B：200张整批平均{float(b['batch_seconds_mean']):.3f}秒，批间标准差{float(b['batch_seconds_sd']):.3f}秒；均摊{float(b['ms_per_image']):.3f}毫秒/张，吞吐{float(b['throughput_ips']):.3f}张/秒；所有重复最大allocated {float(b['peak_allocated_mib_max']):.3f}MiB、最大reserved {float(b['peak_reserved_mib_max']):.3f}MiB。",
 f"B/A时间比{ratio:.4f}，每输入图平均增加{added:.3f}毫秒。每种路径9批共1800次推理输入用于测速；不是1800张独立精度样本。每折每路径3次的原始值、均值/标准差/极值见all_timing_repeats.csv及per_fold_timing_summary.csv，合并批间波动还含折间工作量差异。",
 f"600张现有开发图：A FP{a['fp']}/FN{a['fn']}，B FP{b['fp']}/FN{b['fn']}。B每折40张实际运行定位器，共120次；真正有候选并运行96输入crop编码器的次数为{b['crop_encoder_calls_repeat1']}，无候选不算crop编码但仍计入review与定位器耗时。",'',
 '交付与复现',
 'runs/foldN_A/B_repeatK保存18次timing.json、per_image.csv、predictions.json；job_status.json有精确命令、退出码和整个进程墙钟。configs只包含路径/模型和阈值，execution_code_frozen.json固定实际worker与模型实现SHA。所有PNG打开数、40次真实定位、独立排名规则、600张图像SHA、原checkpoint/head/阈值及代码未改均完成检查。',
 'analysis包含逐次、逐折和整体性能、精度、逐条参考偏差、重复稳定性、A/B配对最终报警和final_audit。crop_rebuild_timed保留三份crop_headN.npz、内部验证阈值和原CPU输出；运行参考及run_crops.py保持接收版本。pilots及batch_numeric_probe为正式测量前的诊断，未计入统计；一次辅助探针默认编码读取错误修正后重跑，原报错保留。',
 '复跑：先在已有Motor完整环境按run_crops.py重建head（或使用包内已冻结head），检查preflight配置路径，在新输出根目录运行run_benchmarks.py；不得覆盖原18次证据。参考重建、模型加载、预热与热态推理必须继续分列。若异地路径改变，保留本协议原件，再单独冻结新配置。',
 '本包不重复装入原始PNG、大模型和权重。224三折完整模型来自motor-resolution-224-448-20261205 Release，定位器来自motor-localization-448-20261206 Release；各模型SHA和所在路径均在协议/配置中，不能跨折混用。新重建的三个npz很小，随包提供。',
 '截图所述GPU交接已在GitHub指输入任务来源；本轮测速结果先作为本地交接保存，没有自动发布新结果到仓库。'
 ]
 (DEST/'交接说明_测速协议结果与偏差.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig');(DEST/'给Jemma的Codex_可直接转发.txt').write_text(message+'\n\n注意：这是真实读PNG到最终报警的同机热态批次测速，B存在200张批量等待，均摊毫秒不是在线响应。原批次与batch1数值差、路由名单变化和全部原始计时均保留；不要用参考分数代替现场模型，也不要按held改阈值。\n',encoding='utf-8-sig')
 display=[]
 for r in overall:display.append({**r,'batch_seconds_mean':f"{float(r['batch_seconds_mean']):.3f}",'ms_per_image':f"{float(r['ms_per_image']):.3f}",'throughput_ips':f"{float(r['throughput_ips']):.3f}",'peak_allocated_mib_max':f"{float(r['peak_allocated_mib_max']):.3f}"})
 fold_display=[]
 for r in folds:fold_display.append({'fold':r['fold'],'path':r['path'],'batch_seconds':f"{float(r['batch_seconds_mean']):.3f} ± {float(r['batch_seconds_sd']):.3f}",'ms_per_image':f"{float(r['ms_per_image_mean']):.3f}",'throughput':f"{float(r['throughput_ips_mean']):.3f}",'peak_allocated':f"{float(r['peak_allocated_mib_max']):.3f}"})
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Motor端到端GPU测速</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1300px;margin:auto;padding:28px;background:#f6f8fa;color:#213044}h1,h2{line-height:1.4}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce3eb;text-align:left;white-space:nowrap}th{background:#e6eef5}p{white-space:pre-wrap}.flag{padding:18px;background:#deedf5;border-left:5px solid #236f9b}</style><body><h1>Motor端到端测速：224初检与20%局部复查</h1><p class="flag">18次独立进程 · 每路径每折3次 · batch1 · 每批200图，B现场选择40图 · 实读PNG/真实定位/low编码 · 参考仅验收</p><h2>同机热态端到端结果</h2>'''+table(display,[('path','路径'),('batch_seconds_mean','200图平均秒'),('ms_per_image','均摊毫秒/图'),('throughput_ips','图/秒'),('peak_allocated_mib_max','峰值allocated MiB'),('fp','FP/300正常'),('fn','FN/300缺陷')])+'''<p>均摊耗时不是在线单张最终响应；B必须等全批初检后才能选图，等待及排序另列。这里包含PNG读/解码，模型加载/预热/CPU头重建不在热态主计时内。</p><h2>每折各3次：平均±标准差</h2>'''+table(fold_display,[('fold','折号'),('path','路径'),('batch_seconds','200图秒，均值±SD'),('ms_per_image','毫秒/图'),('throughput','图/秒'),('peak_allocated','峰值allocated MiB')])+'''<h2>原始18次计时</h2>'''+table(raw,[('fold','折'),('path','路径'),('repeat','重复'),('batch_seconds','批秒'),('peak_allocated_mib','allocated MiB'),('initial_png_decode_ms','初检PNG毫秒'),('initial_compute_ms','初检计算毫秒'),('batch_sort_ms','排序毫秒'),('review_png_decode_ms','复读毫秒'),('review_detector_ms','定位器毫秒'),('review_crop_ms','low裁块毫秒')])+'''<h2>测速协议、数值偏差和完整边界</h2>'''+''.join('<p>'+html.escape(s)+'</p>' if s else '<hr>' for s in lines)+'''</body></html>'''
 (DEST/'实验报告.html').write_text(page,encoding='utf-8');save(BASE/'environment_packages.json',{k:version(k) for k in ['torch','torchvision','numpy','scipy','scikit-learn','Pillow']});print('RUNTIME_REPORT_COMPLETE',message,flush=True);package()
def package():
 files={}
 for p in BASE.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:files['runtime_20261206/'+str(p.relative_to(BASE)).replace('\\','/')]=p
 for p in DEST.rglob('*'):
  if p.is_file() and p.suffix!='.zip' and p.name not in ['文件索引.csv','ZIP校验.json']:files[str(p.relative_to(DEST)).replace('\\','/')]=p
 write(DEST/'文件索引.csv',[{'archive_path':arc,'bytes':p.stat().st_size,'sha256':sha(p)} for arc,p in sorted(files.items())]);files['文件索引.csv']=DEST/'文件索引.csv';path=DEST/'完整交接_Motor端到端测速代码与结果.zip'
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for arc,p in sorted(files.items()):z.write(p,arc)
 with zipfile.ZipFile(path) as z:assert z.testzip() is None
 record={'file':path.name,'bytes':path.stat().st_size,'sha256':sha(path),'entries':len(files),'zip_crc_read_check':'passed','large_models_raw_images_duplicated':False,'rebuilt_crop_heads_included':True};save(DEST/'ZIP校验.json',record);print('RUNTIME_HANDOFF_COMPLETE',record,flush=True)
if __name__=='__main__':main()
