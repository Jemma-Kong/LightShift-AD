# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Motor端到端测速（2026-12-06）
- 任务书、run_crops.py和冻结参考来自输入提交37b776d；初检/定位模型来自此前两个公开Release，固定SHA引用，不重复入Git。
- Torchvision ResNet18及Faster R-CNN实现、ImageNet权重与Motor固定M2AD数据各自条件适用；本轮是已有开发集的部署链路核对，不是新盲测，项目许可证仍未确定。
- 新计时入口真实运行模型、选择和框，参考只用于事后验收；原始PNG不进入Git。
