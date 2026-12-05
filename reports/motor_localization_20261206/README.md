# 448定位三折：冻结结果

同600张折外图（正常300、缺陷300），448分类器FP2/FN16，检测器FP2/FN127；检测器找回10、新漏121。三个det_foldN目录保留原始held/val/thresholds；analysis包含孔洞十灯、所有框与独立IoU复算。

不要只引用hole_1_003的10张找回：只有5张满足定位，其余孔洞实物大量漏检。四实物39张可辨识图中，检测器检出15，定位10。

[完整交接、运行环境与模型Release](../../docs/handoffs/motor_localization_20261206/README.md)
