# Motor分辨率开发对照：固定结果

每尺寸600条折外预测，正常/缺陷各300；两尺寸逐张配对。224 FP3/FN14，448 FP2/FN19；找回6、新漏11（10张孔洞），新增误报2、消除误报3。

`analysis/combined_metrics.csv`为合并指标，`fold_metrics.csv`保留每折阈值与成绩，`paired_object_bootstrap.csv`为按实物配对区间。六个`dev_SIZE_foldN/`目录含原始held/validation预测及审计。原训练集开发结果不能与此前原测试集95%直接比较。

[方法、环境、限制与Release](../../docs/handoffs/motor_resolution_20261205/README.md)
