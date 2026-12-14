# Motor 无监督光照路由与监督缺陷对照

这是正常-only主线之外的**监督探索实验**，不能把其高分作为normal-only方法改进的成绩。

实际运行代码、1000行固定manifest和官方Motor标签子集在本目录。原图、模型、缓存、原始日志见[研究交接Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-handoff-20261205)。

```powershell
# Python3.12，先按Release环境说明安装固定CUDA PyTorch
python -m pip install -r experiments/motor_unsup_20261205/requirements.txt
python experiments/motor_unsup_20261205/prepare_weights.py
python experiments/motor_unsup_20261205/prepare_data.py
python experiments/motor_unsup_20261205/experiment.py cache
python experiments/motor_unsup_20261205/experiment.py cluster
python experiments/motor_unsup_20261205/experiment.py supervised
python experiments/motor_unsup_20261205/experiment.py test
python experiments/motor_unsup_20261205/patchcore_same_split.py
```

请在新研究目录执行训练；保留冻结结果，不覆盖测试文件。PatchCore入口默认要求已有`patchcore_comparison/protocol_frozen.json`，其原始冻结版本见reports目录，复跑前应复制并记录新运行ID。基线专用入口`train_baseline.py`只在新的`--out`目录写结果，直接调用同一原训练函数。

模型训练：统一ResNet18使用train600标签，固定layer3以前、微调layer4+FC；组专家从该训练集模型初始化，再仅用本组数据微调。光照CAE/VAE/IDEC不使用照明或缺陷标签拟合。

推理：Release提供单文件完整基线checkpoint及`predict_baseline.py`，仅接收图像像素；不需要光照编号或Good/NG路径。组专家入口为`predict.py`。

数据协议与原仓库normal-only manifest不同，**不要将本实验manifest喂给旧normal-only校验器**，也不修改旧校验器以接受缺陷训练标签。
