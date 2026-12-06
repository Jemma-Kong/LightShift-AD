成员一 GPU：Ring 第一折局部复查

目的：用 Ring 自己的训练数据拟合模型，验证 Motor 的 20% 复查策略是否可复用。本折开发评估为 200 张、20 个实物；结果不能单独证明跨零件普适性。
数据：Ring_fold0.csv 仅取官方训练子集的视角 000，每个实物的 10 张图像完全处于同一角色。fit 320 张、val 80 张、held 200 张。均按 image_anomaly 算误报和漏检。
运行：在带 CUDA 的 PyTorch/torchvision 环境解压，安装 numpy scipy scikit-learn pillow requests joblib。先执行 python -c "import torch; assert torch.cuda.is_available()"。
一键运行：python -u run_gpu.py 。程序会复用包内已完成的初检；缺数据或权重时从官方源补齐。以下为手动分步运行说明。
1. 数据和初检结果若已随交接包提供，可直接运行 python ring_local.py。缺原图则运行 python prepare_ring_fold0.py（按清单读取官方 Ring.zip 字节段并校验 CRC），缺初检分数则运行 python ring_initial.py。运行脚本前切换到本目录。
2. 初检沿用 ImageNet ResNet18，固定到 layer3，训练 layer4 与 FC。训练部分选权重，内部验证集按 balanced accuracy 定初检阈值。定位器使用 fit 区可辨缺陷掩膜生成的框和正常样例，训练 12 轮。掩膜用灰度 >=128 的八邻域连通区域生成框。
3. 每批 200 图，只在初检放行图中按 0.75×初检分数秩 + 0.25×中央暗度秩排序，复查前 40。用预测第一框取低分辨率局部裁块，复核分数超过验证集正常图最高分才追加报警。若无候选框沿用初检。请勿按留出图改阈值或换种子。
4. 交回 fold0_local/summary.json、paired_200.csv、detector.pt、crop_head.npz、运行日志与环境版本。定位器/阈值范围或配置有变化时使用新目录，防止旧模型复用。
5. 两条路径 GPU 端到端计时仍须在同机单独完成。训练时长和缓存推断耗时不能当作产线响应时间。
完成训练后运行 python time_ring.py，沿用 Motor 同机 A/B 各三次测速。交回 fold0_timing/comparison.json 及各次 timing.json；若报警与离线表有差异，保留两组结果。
