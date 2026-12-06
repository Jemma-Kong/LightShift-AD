# 成员二：文献整理与实验对接

先打开[可编辑的文献索引](reading_index.csv)。按题名合并了两张历史表，补入孔洞专题和本轮暗图增强论文。历史行保留原整理人的阅读状态；摘要笔记、未核实条目和未获取的链接都需要核查后再进报告。

## 12 月 7 日先交给成员五的一页笔记

1. 先读 Zero-DCE 的方法和第 4.2.3 节。作者用低光人脸检测评价增强后的图。记下输入、固定的下游检测器、评价指标和原图对照，再说明 vial 上将用误报、漏检和逐图变化检验迁移效果。[论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.html) · [官方权重](https://github.com/Li-Chongyi/Zero-DCE)
2. 读 FeatEnHancer，解释增强特征如何利用下游任务，以及它需要什么训练信号。成员五第一轮使用冻结的 PatchCore，这篇用于讨论第二轮能借鉴什么。[论文](https://openaccess.thecvf.com/content/ICCV2023/papers/Hashmi_FeatEnHancer_Enhancing_Hierarchical_Features_for_Object_Detection_and_Beyond_Under_ICCV_2023_paper.pdf)
3. 选读 Retinexformer，找一项与提亮后噪声或细节变化有关的对照，记录页码或图表。用它说明为什么需要同时查看正常瓶和真缺陷。[论文](https://openaccess.thecvf.com/content/ICCV2023/html/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.html)

交给成员五时，每篇写清“原文在哪个任务验证了什么、我们借鉴哪一步、vial 上还要验证什么”。配上[成员五真实检查结果](../../reports/member4_report_kit/vial/HANDOFF.md)和[11 张配对案例](../../reports/member4_report_kit/vial/case_selection.csv)。四组实验是原图、仅暗图 Gamma、仅暗图 Zero-DCE、全部图 Zero-DCE。

## 12 月 8 日交给成员一、四的材料

- 更新文献索引，按数据与基线、光照分组、暗图增强、热力图复核、局部检测与效率组织。每个用于答辩的论点补上原文位置、训练标签、数据集和限制。对成员三已有核对记录保留署名。
- 写一页相关工作摘要，每段对应[实验总报告](../../reports/member4_report_kit/README.md)中的一个问题。光照专家和固定 20% 复查若没有直接文献依据，写成组内实验设计；工业类别上的效果引用组内实验。
- 9 日给成员四 PPT 可用的引用和图表出处，13 日前随补验修订。PatchCore 论文的 99.6% 对应初代 MVTec AD 的集成设置；报告须写明基准与指标。

## 已有资料

[首轮论文笔记](01_论文笔记_成员二.md) · [第二轮调研](07_新增文献_第二轮调研.md) · [原始对比表、第二轮清单与孔洞专题](../../reports/member4_report_kit/literature/) · [原交接说明](../handoffs/member2_2026-12-04.md)
