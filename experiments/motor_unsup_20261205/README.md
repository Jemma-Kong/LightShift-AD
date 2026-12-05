# 原Motor研究的固定依赖快照

这些文件是分辨率对照实际导入的原始`experiment.fit_head`与`models`、数据来源和权重准备入口。核心训练源码逐字节保留，用于让本PR独立于之前尚未合并的监督交接PR。

本轮入口在相邻`motor_resolution_20261205`。此处不是完整旧研究成果目录；完整已有研究环境及模型请使用[前轮Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-handoff-20261205)。图像和权重不进入Git历史。源experiment.py包含历史其他实验的函数定义，本轮只调用make_resnet/fit_head/阈值与指标辅助函数。
