# Motor448孔洞定位：三折结果交接

源任务为`experiments/motor-localization-448`分支、提交`23da918`。三折固定12轮真实GPU训练已完成。当前配置整体未超过448分类器；局部找回案例和所有新增错误一起保留。

| 方法 | FP/300正常 | FN/300缺陷 | 召回 | 三折平均AUROC |
|---|---:|---:|---:|---:|
| 448分类器，重新按验证正常最大分定阈值 | 2 | 16 | 94.67% | 0.9965 |
| 448 ResNet18-FPN Faster R-CNN | 2 | 127 | 57.67% | 0.9576 |

检测器找回10张、新漏121张；新增误报2、消除误报2。相同总误报数量并不表示误报是相同图。按实物配对的召回差95%区间约[-53.33,-20.67]个百分点，条件于这三个已训练模型。

## 孔洞实物逐项

| 实物 | 分类器检出/10灯 | 检测器检出/10灯 | 可辨识图 | 成功定位可辨识图 IoU≥0.5 |
|---|---:|---:|---:|---:|
| hole_1_003 | 0 | 10 | 10 | 5 |
| hole_2_011 | 10 | 0 | 9 | 0 |
| hole_2_012 | 10 | 0 | 10 | 0 |
| hole_2_013 | 10 | 5 | 10 | 5 |

共4个孔洞实物40图，其中可辨识39图；分类器在可辨识图上检出29，检测器检出15，检测器成功定位10。**整图报警不是成功定位**；localized要求至少一个超过冻结阈值的预测框与任一真值框IoU≥0.5，不表示所有孔洞框均覆盖。

## 方法、校准和解释边界

- 每折沿用实际448分类器的320训练/80内部验证/200折外ID，实物隔离；每尺寸原训练600图逐张折外覆盖一次。只用原train，原验证/测试图未进入本轮GPU运行。
- 正常图空框，detectable=False缺陷从检测训练排除：三折有效训练316/318/318图，验证/折外仍保留全部图级缺陷真值。
- ResNet18 ImageNet骨干，冻结早期层和全部BN运行统计；新128通道FPN/RPN/ROI训练，layer4微调；448、batch2、12固定轮、AdamW2e-4、默认weight_decay0.01、seed42，无增广。没有加载COCO检测预训练权重。
- 两模型分别用同折40张正常验证图最高分冻结阈值，严格大于报警。分类器本轮FN16，不是前轮验证BAC阈值的FN19；不根据held重新调阈值。检测器阈值三折为0.03424、0.88714、0.92633。
- 高分正常验证图对max规则有影响；但检测器折内AUROC也更低，不能将全部差距归因于阈值。score_distributions.csv保留证据。
- 这比较的是架构、监督信息、有效样本和训练预算均不同的两套方法；不能单独归因于位置监督，更不能推广为所有检测器无效。只有4个独立孔洞实物；hole_1_003是原train唯一hole_1，其折外模型没有同亚型训练实物。
- 历史原训练图上的开发结果，不是新盲测；不能与原测试95%横比，也不触碰原验证/测试继续调参。ImageNet预训练已声明，不宣称排除所有上游图片重叠。

## 精准阅读入口

1. `analysis/hole_specimens_10lights.csv`、`hole_per_light.csv`：孔洞实物/逐灯表。
2. `analysis/paired_predictions_600.csv`：全部配对分数、报警、框、IoU与变化。
3. `analysis/fold_metrics.csv`、`thresholds_by_fold.csv`、`score_distributions.csv`：每折成绩及校准证据。
4. `det_fold0/1/2/held.json`、`val.json`、`thresholds.json`：用户要求的原始回传文件。
5. `analysis/final_audit.json`：图像访问、BN/冻结参数及原结果不变检查；独立复算全部IoU与报警计数。
6. `实验报告.html`及案例：红框真值、绿框超过阈值的实际预测。

## 归档与复现

完整包保留三个detector.pt，轻量包含代码/配置/原始输出/训练日志/报告/案例；均省略原始数据。原始文件保留本地，公开副本仅去除个人路径、更新显示的发布状态；SHA映射见publication_provenance.json。原协议LOCAL ONLY字段是GPU执行阶段的历史值，本次发布另获授权。

这是既有Motor完整环境的续跑包。先备好data/Motor与weights/resnet18-f37072fd.pth；三条原始命令见从这里开始.txt。执行原detector_run.py可直接指定完整研究目录和新的输出目录。审计预检还需要前轮resolution_development_20261205的实际验证/折外记录用于逐张核验。不要覆盖归档结果；异地复跑另行冻结本地运行协议。环境Python3.12.13、torch2.11.0+cu130、torchvision0.26.0+cu130、RTX5070 Laptop8GB。

原始数据与预训练/微调权重分别遵循来源条件，项目未确定许可证不替代这些条件。此前私有跨数据集研究不包含在本次发布。

[下载Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-localization-448-20261206)


仓库结果在[reports/motor_localization_20261206](../../../reports/motor_localization_20261206/)，实际执行代码在[experiments/motor_localization_448](../../../experiments/motor_localization_448/)。归档README中路径相对于localization_448_20261206；GitHub轻量结果中相对于reports/motor_localization_20261206。
