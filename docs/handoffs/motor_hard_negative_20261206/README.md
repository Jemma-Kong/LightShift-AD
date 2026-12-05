# Motor困难负样本三折：原模型、随机RoI与困难RoI

**当前固定设置没有显示困难挖掘相对随机微调的额外收益。** 三组在39张可辨识孔洞图上命中同样的10张，新增定位和改善实物数均为0。

| 组别 | FP/300正常 | FN/300缺陷 | 缺陷召回 | 可辨识孔洞定位/39 |
|---|---:|---:|---:|---:|
| original | 2 | 127 | 57.67% | 10 |
| random | 1 | 124 | 58.67% | 10 |
| hard | 1 | 125 | 58.33% | 10 |

hard与random实际误报相同且误报图片相同；hard找回1张缺陷、新漏2张，净多漏1张。孔洞定位没有新增或丢失，改善涉及0个孔洞实物。不能将相对original的微小变化归因于困难样本选择。

## 配对设计与数据隔离

- 仅使用原train的60个实物600图做三折开发。每折32fit/8内部验证/20held实物，原验证/测试图不参与；held实物此前已被用于发现问题，属于开发探索而非新盲测。
- 三个上轮detector.pt分别加载；每折在任何微调前，原验证/held逐图分数、全部框/IoU及报警均精确复现。若不符则中止。
- 两微调组使用相同16个正常实物160张图，每图从同批原RPN候选取一个：hard取原分类层缺陷概率最大者，random均匀抽一个，允许同框。仅一次离线挖掘。
- 相同可辨识fit缺陷GT框向量264/257/277个、相同标签顺序、初始化和批次；每组3轮、batch32、AdamW1e-4默认weight_decay0.01、seed42，均42步。组间重新加载原head，不继承另一组权重/优化器状态。
- 只更新roi_heads.box_predictor.cls_score的2050个参数；其余参数、框回归、所有buffers及BN统计逐字节未变。最终框列表仍可能因分数过滤/排序/NMS变化，不代表回归参数更新。
- 每组分别用本折40张正常内部验证最高分冻结阈值，严格score>threshold；不使用held调阈值或匹配FPR。孔洞定位要求报警框与任一真值框IoU≥0.5，不代表全部孔洞覆盖。

## 结果解释

两种微调都比original少1张误报，但孔洞定位未变；hard并未超过random。配对实物bootstrap的hard−random召回区间跨零，不能认定这一张差别为稳定退步。四个孔洞实物分别定位5/0/0/5张，三组相同。报警精确率基于正常/缺陷1:1的开发组成，不等于产线表现。

mining_score_summary.csv显示“困难”仅是同图候选中的相对最高分，多数绝对分数仍低；这不等于已覆盖验证中的高分正常背景，也尚未证明它就是无收益的原因。不要仅依据AUROC微小变化宣布孔洞改善，不直接按held错误重调阈值。

## 精确文件入口

- `analysis/combined_metrics.csv`、`fold_metrics.csv`：三组全部成绩。
- `analysis/paired_method_changes.csv`：优先看hard_vs_random；`hole_specimens_10lights.csv`、`hole_per_light.csv`、`hole_localization_changes.csv`：逐实物/逐灯及命中集合变化。
- `analysis/paired_predictions_600.csv`：所有配对分数、阈值、框、IoU及判断。
- `roi_foldN/original|random|hard_held.json`及`*_validation.json`：原始输出；`mining.json`为所选区域及原概率。
- `roi_foldN/paired_training_audit.json`：配对向量、初始head、batch哈希与参数冻结；`original_*_reproduction.json`为精确复现记录。
- `analysis/mining_score_summary.csv`与`score_distributions.csv`：采样难度和分数/阈值证据。

## 权重、失败记录及复现

交接ZIP保留六个random/hard_cls_score.pt，是分类层完整权重而非数值差值。先加载上轮同fold完整detector.pt，再对model.roi_heads.box_predictor.cls_score调用load_state_dict(新文件['state_dict'])，不能跨折加载。上轮大模型及SHA来自[定位Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-localization-448-20261206)，本包不重复分发原始图片或这三个旧模型。

收到的compare_roi.py、detector_run.py和fold0/1/2.json未改；只增审计包装器。第一次包装器路径拼接错误在复现阶段中断、未微调，完整记录保留于history/audit_path_join_fix；修复后正式三折均退出0，不将失败尝试混入最终结果。

这是既有完整Motor环境的续跑包。归档工作目录为hard_negative_20261206，GitHub代码在experiments/motor_hard_negative_20261206，结果在reports/motor_hard_negative_20261206。按运行说明传入包含data/Motor的study-root及包含det_fold0/1/2的previous，使用全新out。审计预检还需前轮原始val/held/threshold输出；不要覆盖冻结证据。环境Python3.12.13、torch2.11.0+cu130、torchvision0.26.0+cu130、RTX5070 Laptop8GB。

公开副本仅去机器路径及更新显示的发布状态，原始和公开SHA映射见publication_provenance.json。原协议的local字段是执行阶段历史值，本次另获授权。历史私有跨数据集研究不在本次发布中。数据/权重遵循各自上游条件，不替代仓库未确定的项目许可证。

[完整报告、代码、输出、日志和六个分类层权重ZIP](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-hard-negative-20261206)


[实际运行源码](../../../experiments/motor_hard_negative_20261206/) · [全部逐图结果](../../../reports/motor_hard_negative_20261206/)
