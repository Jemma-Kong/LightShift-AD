# 成员三 v4 公共缓存与探索结果

2026-12-05 · 实验 `member3-v4-cache` · 原始基线代码版本 `29499db`，导出入口代码版本 `8d1ecb4`。本轮采用 Kaggle CPU、MVTec AD 2 镜像、256×256 输入、冻结的 Wide ResNet-50-2、候选上限 8192、特征库上限 1024、种子 42。A0 的图像报警阈值为正常校准分数均值加三倍总体标准差。

## 首轮与本轮

| 类别 | 首轮原始结果 | v4 导出 | 公共探索 AUROC | 误报 FP / 正常 | 检出 TP / 异常 |
|---|---|---|---:|---:|---:|
| `can` | [指标](can/metrics.json) · [逐图分数](can/scores.json) | 46 张校准图和 162 张公开图 | 0.4755 | 34/72 | 38/90 |
| `sheet_metal` | [指标](sheet_metal/metrics.json) · [逐图分数](sheet_metal/scores.json) | 19 张校准图和 114 张公开图 | 0.7481 | 0/24 | 9/90 |
| `vial` | [指标](vial/metrics.json) · [逐图分数](vial/scores.json) | 291 张训练图、41 张校准图和 140 张公开图 | 0.8093 | 0/35 | 31/105 |

- `can` 和 `sheet_metal` 直接加载首轮特征库。与首轮逐图分数对比，208 张与 133 张图的最大绝对分差分别为 `1.31e-5` 和 `1.56e-5`。沿用原阈值时，341 张图的报警判定逐张一致。
- `vial` 从 291 张正常训练图建库。41 张独立正常图给出 A0 阈值 `2.69825464`。公开探索图按场景分为 98 张开发图和 42 张检查图，同场景的各光照图留在同一组。表格合报两组，当前结论限于公开探索集。完整分组指标见 [vial v4 A0 记录](vial/v4_a0_metrics.json)。
- A1 脚本已通过合成自测，真实对照待成员四提供逐图自动 `group_id`。上表全部是 A0 或其首轮对应结果。

## 复现与产物

[运行说明与字段](../../baselines/patchcore/README_v4.txt) · [Kaggle CPU 运行记录与输出](https://www.kaggle.com/code/yaoyilv/lightshift-ad-member-3-v4-cpu-cache)

按仓库约定通过外部 Output 交接缓存。`vial` 的 472 张原始 float32 特征共 30 个分片。`file_index.json` 逐文件记录形状和 SHA-256。成员五使用轻量距离网格与分数开展聚合对照。

| 输出 | SHA-256 |
|---|---|
| `v4_light_results.zip` | `f57e06f5c92e12736b503c74485fdebc2ac0359acf7e0064609d7e6e466dea0c` |
| `vial/export/file_index.json` | `4349230e72d1cd3dd2e819e6d1932160add847d6f6eb5ff4b692fe097b1d933b` |
| `vial/export/manifest.json` | `ba5a897bae4ec9fe0e36b9893a877a811ce23a69756dbb19a80015119445a220` |
