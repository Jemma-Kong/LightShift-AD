LightShift-AD v4 | 成员三公共基线接口
参考快照 29499db，沿用组内 v4 GPU 包中的原始 baseline.py。新增入口随包提供，准确源码以 source_sha256.json 识别。

数据角色
train = AD 2 train/good，供建库。
calibration = validation/good，独立正常校准。
development 和 check = 已用过的 test_public，探索用。固定 seed 42 的哈希规则按类别和标签分别分出约 30% 的场景给 check，同一场景的各光照一起分配。标签仅用于分层和计算指标。这个分配待小组确认后作为共享探索口径。
test_private 与 test_private_mixed 只在覆盖表中盘点目录文件。私有标签未知，mixed 是文件名后缀。文件前缀计数是可追溯的场景代理；跨 good 和 bad、跨官方分区，相同编号不自动视为同物体。
pairs.csv 只连官方公开集内同类别、同标签目录、同场景前缀的 regular 与其他光照图。配对用于机制分析；最终单图规则不得读取配对参考图。

命令
环境用 Python 3.12/3.13、匹配的 torch 和 torchvision、Anomalib 2.2.0、NumPy、SciPy、scikit-learn、matplotlib、Pillow。Kaggle Notebook 中已配置；终端先准备兼容的 PyTorch 环境，再安装 requirements.txt。
所有 --out 指向新目录。<root> 直接包含 vial/、can/、sheet_metal/。

python patchcore_cache.py scan --root "<root>" --category vial --out run/vial/audit --require-complete
python patchcore_cache.py build --root "<root>" --category vial --manifest run/vial/audit/manifest.json --out run/vial/bank --device cuda
python patchcore_cache.py export --root "<root>" --category vial --manifest run/vial/audit/manifest.json --bank run/vial/bank/memory_bank.pt --out run/vial/export --device cuda --features train calibration development check

已有库从 export 开始即可。下游自建清单保留本 manifest 字段；训练行使用 role=train、label=0，路径必须在 --root 下。校准和评估行仅由 export 使用。
默认输入 256×256，Wide ResNet-50-2 的 layer2/layer3，候选特征上限 8192，库上限 1024，种子 42，batch=8，分片 16 图。
export 只需读图和现有库。设置 --features 才导出对应角色的特征。每张图的完整 1536×32×32 float32 特征约 6 MiB，16 图约 96 MiB，规划足够磁盘。运行时实际显存峰值见 export_info.json。缓存与库文件供产物存储使用。
同一次 export 用上游实际分数和最近邻距离，分开保存。重载时检查库维度、数值、SHA-256 和首批分数；旧库对照如可用，另附与首轮逐图分数核对。

文件
audit/coverage.csv 按类别目录、分区、标签目录和记录光照计数；scene_ids 是文件名前缀计数。coverage.json 写入分组前的正常图供应情况。
audit/manifest.json 是输入清单。export/manifest.json 带原始分数、网格/特征位置（下标从 0 起）、原图尺寸和 patch 网格尺寸。坏品的 mask_native_pixels、mask_256_pixels 用原始和缩放真值计算；mask_lost 表示原始非空而 256 网格为空。
audit/repo_manifest.csv 兼容仓库数据协议 v0.1。development 和 check 在仓库 split 中都记作 dev，并用 evaluation_role 保留探索内部分区，正式 test 暂无数据。仓库 CSV 的 group_id 指实物场景；A1 独立 group_id.csv 的 group_id 指由成员四预测的成像状态。
distances_*.npy 为 N×H×W float32，每格是距库中最近特征的欧氏距离，插值和高斯平滑前。features_*.npy 为 N×C×H×W float32，是骨干、池化、层级拼接后的 patch 特征。两者下标由各自字段指定。
raw_score 是 Anomalib 的原始重加权整图分数。file_index.json 含分片的形状、类型和逐文件 SHA-256。
a0_metrics.json 用校准集算出的全局阈值分别报告探索开发、检查和全部公开探索结果。标签仅供评价，热图未被用作原始网格。
bank_info.json / export_info.json 记录命令输入哈希、设备和实际运行耗时/显存。run.log 含完整命令和运行输出。

A1 接入
采用成员四基于正常训练图产生的自动 group_id，CSV 列 id,group_id，id 与 manifest 完全匹配。推理分组输入限当张图，经批准的分组器输出即可。真实光照和标签仅出现在评价输出。
python compare_thresholds.py --self-test
python compare_thresholds.py --manifest run/vial/export/manifest.json --groups group_id.csv --out run/vial/a1 --min-calibration 5

默认分组至少 5 张正常校准图是这次预留的保守执行参数，小组可在看结果前定案。缺组/低于最小数使用同类 A0 全局阈值，并打印降级原因。全体降级的状态为 blocked_all_fallback。未收到组表时，全组校准条件和真实 A1 指标均待确认。测试图只用于探索评价。
