# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Motor448定位开发结果（2026-12-06）
- 输入来自本仓库experiments/motor-localization-448分支提交23da918，原detector_run.py、三折清单及原GPU工作包可追溯。
- Motor原图/标注来自[ChengYuQi99/M2AD固定revision](https://huggingface.co/datasets/ChengYuQi99/M2AD/tree/05abc5d03167354a7ef98541236b5c0bd00abadf)，原始数据不加入Git；案例为该公开研究数据的真值和实际预测示意。
- ResNet18 ImageNet来自torchvision官方权重；FPN/Faster R-CNN使用torchvision实现，未复制其库源码，未加载COCO检测权重。模型资产在Release，上游条件各自适用。
- 本轮为监督框检测开发对照，不作为原normal-only方法改进，也不宣称项目许可证覆盖数据或预训练资产。
