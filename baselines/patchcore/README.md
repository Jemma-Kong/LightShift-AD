# 首轮 PatchCore 基线快照
来源：成员三2026-12-03提交；源码原样保留。Notebook内嵌相同脚本，尚未增加缓存/分辨率参数。
依赖Anomalib 2.2.0。完整环境见reports/exploratory下各类别config.json；requirements并非完整锁文件。
Kaggle导入notebooks/lightshift_baseline.ipynb，添加zaidenthiha/mvtec-ad-2-dataset，启用GPU与Internet，再从头运行。Notebook目前只跑can和sheet_metal，输出/kaggle/working/results。
独立脚本示例：
```bash
python baselines/patchcore/baseline.py --root /path/to/ad2 --category vial --out /path/to/results/vial --device cuda
```
已交付分数经独立复算，但维护者尚未完成端到端GPU复跑。256直接缩放和8192候选/1024库是探索配置；像素指标在256网格计算，can有6张异常掩码缩空。新算法尚未实现于本文件。

## v4 公共缓存

`patchcore_cache.py` 支持检查数据划分、按清单建库以及用固定库导出。导出的原始 patch 距离网格与 PatchCore 的重加权整图分数分别保存，供下游复用。`compare_thresholds.py` 在已有分数上对照统一阈值和分组阈值。运行命令和字段见 [v4 使用说明](README_v4.txt)，首轮结果和新增 `vial` 记录见 [结果索引](../../reports/exploratory/member3_v4.md)。
