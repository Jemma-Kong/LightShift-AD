# 448局部检测：原始任务与真实GPU执行源码

detector_run.py和fold0/1/2.json逐字节保留提交23da918输入。detector_audited.py只增加访问守卫、冻结状态检查及每步损失记录，不改变网络、优化器或固定12轮配方。GPU合成自检进程的模型未用于正式训练。

在原完整Motor环境内，将此目录作为localization_448_20261206工作目录使用；或者直接调用原脚本并传--study-root和全新--out。预检需要前轮448执行记录，原图、前轮环境和权重不在Git。

[实际成绩和限制](../../docs/handoffs/motor_localization_20261206/README.md) · [原始预测](../../reports/motor_localization_20261206/)
