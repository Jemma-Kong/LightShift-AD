# 成员一 GPU 交接 · Motor 端到端测速
本轮交付是测速任务书、复查头重建代码及冻结参考输出。请在原 Motor GPU 环境完成计时入口并一并交回。当前阶段尚无 GPU 延迟成绩。

## 先恢复同一条推理路径

- 使用原研究数据目录 STUDY（data/Motor 与 weights/resnet18-f37072fd.pth）。逐折加载 224 分辨率开发实验的原分类器权重和折阈值，见 [分辨率实验发布](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-resolution-224-448-20261205)。注意三折各自的冻结前缀 FP16 边界。
- 定位器使用 [448 定位发布](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-localization-448-20261206) 的原 det_fold0/1/2 模型及 detector_run.py。
- 在解压目录执行 python run_crops.py --study-root "STUDY" --out crop_rebuild --device cpu。导出三份 crop_headN.npz。复查网络为冻结 ImageNet ResNet18 的全局池化特征，线性头取 sigmoid(feature @ coef.T + intercept)。本轮只用 low 路径。重建用时单列。
- 先核对逐折初检与 initial224_foldN.csv；用 reference_crop_foldN.csv、reference_thresholdsN.json 对照低分辨率裁块得分、阈值、最终报警和复查名单。发现偏差记录路径、分差和报警变化。不要用折外标签校正阈值。

## 两条实测路径

A：从原始 PNG 读取、解码、预处理、真实运行 224 分类器，输出冻结阈值下的报警。

B：同样初检。对放行图计算原图中央半宽半高区域的灰度均值。在每折 200 张的一批内，按放行图的初检分数升序排名和中央暗度升序排名（暗度等于亮度取负），分别取平均并列秩，优先级为 0.75×分数秩＋0.25×暗度秩。优先级降序，相同按路径升序，取 40 张。在选中图上现场运行 448 检测器，用第一候选框映射至原图。按 run_crops.py 的 pair 几何从整图缩至 224 后的图上裁出 96 输入（只算 low 一路）。复查阳性追加报警。无候选时沿用初检结果。冻结 CSV 和 JSON 只作验收；计时路径要实际产生分数、选图和框。

## 计时和验收

同机、batch size 1、相同图片及顺序。分别仅加载当条路径所需模型。预热后每折各跑至少三次，交替 A/B 顺序；CUDA 同步后以墙钟计时，注明系统缓存状态。报告每折整批总时长、均摊毫秒/张、吞吐、峰值 allocated 显存和重复波动。按图记录初检及复查耗时，可另报单图计算耗时 P95；这是批次选图，批次等待与排序时间另列，避免把计算耗时当在线单图响应时间。原图重复读取或缓存策略写入配置，文件加载、预热、头部重建与热态推理分列。

交回实际测速脚本、命令、软硬件版本、每次原始计时、逐图报警和偏差记录。每折 200 张、40 次复查。CPU 冻结参考：600 张，A 误报 3 / 漏检 14；B 误报 3 / 漏检 4。若 GPU 决策不同，报告实测结果及原因。数据为已有开发集，成绩用于核对链路。