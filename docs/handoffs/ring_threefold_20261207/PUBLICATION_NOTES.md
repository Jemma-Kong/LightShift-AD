# 发布检查记录

本地Windows的13项检查先通过；首次Linux CI在读取审计原始路径`fold1\benchmark_worker.py`时把反斜杠当作文件名，导致一项测试报FileNotFoundError。修复仅把测试读取的相对路径分隔符兼容为`/`，原始审计字段、实验源码、权重与预测不变。

失败Actions记录保留：[首轮Linux检查](https://github.com/Jemma-Kong/LightShift-AD/actions/runs/47689048532/job/146207080794)。最终发布以修复后提交的CI与附件SHA校验为准。
