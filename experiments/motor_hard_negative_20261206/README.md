# 困难负样本三折：收到的源代码与审计包装

compare_roi.py、detector_run.py、三折JSON保持实际执行版本。运行说明.txt为原始三条命令；compare_audited.py只增加复现/访问/配对检查及分类层权重保存，不改变三轮配方。

请在既有完整Motor环境中按归档布局hard_negative_20261206复跑，传入上一轮三个完整detector及其原始val/held记录，使用新out；GitHub本目录不含原图或大模型。

[完整交接与模型](../../docs/handoffs/motor_hard_negative_20261206/README.md) · [冻结输出](../../reports/motor_hard_negative_20261206/)
