# 成员四：实验总报告与 PPT 资料

按下面顺序读。每项实验保留原始划分、监督方式和阈值，表格可下载。12 月 8 日交已有实验总报告初稿，9 日开始做 PPT，13 日前纳入补验。

## 实验顺序和可引用的证据

| 实验 | 可写入报告的观察 | 报告与原始数据 |
|---|---|---|
| MVTec AD 2 首轮基线 | can、sheet_metal、vial 的计数、监督条件和结果限制见原报告。vial v4 的 140 张公开图包含 98 张开发图和 42 张检查图。 | [三类基线](../exploratory/README.md) · [v4 缓存与指标](https://github.com/Jemma-Kong/LightShift-AD/blob/f3dac9fbfbaec8382ce8a15ecdba3c3ba720263e/reports/exploratory/member3_v4.md) |
| can 光照增强 | 成员四首轮对照 B0、B1、A1、A3、A4，增强发生在正常特征库构建阶段。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/8a2881e5e1f66c12e92cb6f9de5c3d7e55dc8420/reports/member_4/README.md) |
| Motor 分光照专家 | 内部 200 张评估图上，统一监督模型误报 5、漏检 5，分组专家误报 6、漏检 7。与 PatchCore 比较时注明缺陷标签使用差异。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/1107a64b118e3f44ee5fcd908d16031ad718a1a6/reports/exploratory/motor_supervised_20261205/README.md) · [核对数据](https://github.com/Jemma-Kong/LightShift-AD/blob/1107a64b118e3f44ee5fcd908d16031ad718a1a6/reports/exploratory/motor_supervised_20261205/study/selected_cluster_summary.csv) |
| Motor 分辨率 | 600 张开发图，224 到 448 后漏检从 14 增至 19。逐张比较找回 6 张，同时新增漏检 11 张。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/8b1b0ac515b0c02d85295ded48a1250ca9bbcc00/reports/motor_resolution_20261205/README.md) · [核对数据](https://github.com/Jemma-Kong/LightShift-AD/blob/8b1b0ac515b0c02d85295ded48a1250ca9bbcc00/reports/motor_resolution_20261205/analysis/all_paired_predictions.csv) |
| Motor 孔洞定位 | 39 张可辨识孔洞图中 10 张的报警框 IoU 达到 0.5。整图报警和框定位分别报告。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/e64a8070116291d5572165827520b93f358f3d78/reports/motor_localization_20261206/README.md) · [核对数据](https://github.com/Jemma-Kong/LightShift-AD/blob/e64a8070116291d5572165827520b93f358f3d78/reports/motor_localization_20261206/analysis/localization_summary.json) |
| 困难负样本 | 随机微调与困难区域微调分别漏检 124、125 张；两组定位命中相同的 10 张孔洞图。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/b8b1d4e9ee726a23bd602b53a7e2d6ce4e750ee4/reports/motor_hard_negative_20261206/README.md) · [核对数据](https://github.com/Jemma-Kong/LightShift-AD/blob/b8b1d4e9ee726a23bd602b53a7e2d6ce4e750ee4/reports/motor_hard_negative_20261206/analysis/paired_method_changes.csv) |
| Motor 20% 局部复查与测速 | 同批 600 张开发图上，误报均为 3，漏检由 14 降至 4。含读图的批均耗时由 28.96 增至 39.29 毫秒/张。重复测速不增加样本量。 | [原报告](https://github.com/Jemma-Kong/LightShift-AD/blob/bd8db2cc78ee417e35122a8abef52471baaf93a2/reports/motor_runtime_20261206/README.md) · [核对数据](https://github.com/Jemma-Kong/LightShift-AD/blob/bd8db2cc78ee417e35122a8abef52471baaf93a2/reports/motor_runtime_20261206/analysis/paired_decisions_600.csv) |
| Ring 第一折局部复查 | 用 Ring 训练实物重新拟合模型，沿用 Motor 的 20% 选图规则。在 20 个留出实物的 200 张图上，误报 49 → 50，漏检 10 → 10。批均耗时 95.35 → 142.81 毫秒/图，A、B 各测三次。 | [逐图预测](ring_fold0_cases/paired_offline_and_gpu_200.csv) · [指标](ring_fold0_cases/metrics.csv) · [逐次测速](ring_fold0_cases/comparison.json) |
| vial 聚合与报警复核 | 合成预实验验证代码。真实检查组中，调低整图阈值后检出 22/28，误报 3/14。加入面积与连通性复核后，逐图报警完全相同。 | [早期自测](synthetic_review.txt) · [真实实验说明](vial/HANDOFF.md) · [分组结果](vial/comparison.csv) · [逐图预测](vial/image_results.csv) |
| vial 暗图增强 | 42 张检查图上，原图、仅欠曝 Gamma、仅欠曝 Zero-DCE 均检出 22/28，误报 3/14。全图 Zero-DCE 检出 28/28，误报 8/14。新增检出的 6 张来自同一缺陷场景，新增误报的 5 张来自同一正常场景。 | [成员五交接](vial_dark/HANDOFF.md) · [逐图表](vial_dark/results/per_image.csv) · [PPT 案例图](vial_dark/results/case_page.png) |

## 可以马上做的案例页

**Ring：同一处划伤为什么连续漏检？** 同一个划伤实物在 10 种光照下均被初检放行，40 张复查图只选中其中 2 张。两张的实际裁块都包含全部 366 个划伤标注像素；复核分数为 0.965862 和 0.991152，均低于冻结阈值 0.991768。新增误报的正常件得分 0.997525。图中青色为真实划伤、橙色为首选框、紫色为实际裁块。[三张案例图](ring_fold0_cases/three_cases.png) · [像素覆盖表](ring_fold0_cases/mask_overlap.csv)

**vial：增强让哪些区域更显眼？** 三个瓶子各有七种光照。正常瓶 good/004 新增五张误报，其中四张增强后热图峰值靠近瓶身标记。缺陷瓶 bad/011 的六张非欠曝图在增强后从漏报转为报警。与真实掩膜对齐后，六张图的热图峰值命中缺陷均为零，缺陷内外的平均响应均升高。第七张欠曝对照增强前后均报警，两次峰值都在缺陷外。七张图对应同一实物。[真实轮廓叠图](vial_dark/bad011_location/seven_lights.png) · [逐光照核验表](vial_dark/bad011_location/seven_lights.csv)。[配对案例页](vial_dark/paired_review/vial_pair_case_page.png) · [21 张逐图分数](vial_dark/paired_review/vial_paired_scores.csv)

[11 张案例清单](vial/case_selection.csv) 列出 bad/011 的 7 种光照，以及两个正常场景各自的常规光、欠曝图。用 id 在本地数据集的 vial/test_public 下定位。按场景排图，标明真值、分数和是否报警。原图由成员三提供或从项目使用的 MVTec AD 2 数据获取。

[开发组反例热力图](vial/development_counterexamples.png) 已可使用。它展示的是开发组反例，与检查组的 11 张案例分开展示。

## 写报告与交接

每节写清研究问题、对照条件、数据划分、误报和漏检、典型错误以及据此做的下一次调整。方法背景见[已收集的文献材料](literature/)，最终文献总表由成员二补齐。数字与成员三核对，特别标明独立实物数、图片数和监督条件。

12 月 8 日初稿可纳入成员五的[四组汇总](vial_dark/results/summary.csv)和[六张欠曝重点图分数](vial_dark/results/six_priority_samples.csv)。运行日志、配置、Notebook 和评分脚本见[完整交付目录](vial_dark/)。Ring 第一折已可纳入初稿，跨折结论等后两折完成后补入。

成员一另用现有分数作了探索性补算。将全图增强阈值取为开发组正常分数第十高值，严格大于该阈值才报警，使开发组误报数与原图同为 9。开发组漏检由 7 增至 23，检查组漏检由 6 降至 5、误报由 3 降至 2。该分析在查看首轮结果后提出，引用时单列。[补算阈值与计数](vial_dark/posthoc_threshold.csv)
