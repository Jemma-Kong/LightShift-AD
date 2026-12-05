# 困难负样本三组固定结果

同600张原train折外图：original FP2/FN127，random FP1/FN124，hard FP1/FN125。三组在39张可辨识孔洞图上命中相同10张，hard没有新增孔洞定位或改善实物。

roi_fold0/1/2提供三组原始validation/held输出、mining和审计；analysis提供完整配对、孔洞实物/逐灯结果。优先看hard_vs_random，而不是把额外三轮训练收益归给hard。

[完整交接、环境与ZIP下载](../../docs/handoffs/motor_hard_negative_20261206/README.md)
