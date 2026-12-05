# Motor：224 / 448 实物隔离三折开发对照

同600张原训练图的折外配对结果：正常300、缺陷300。当前固定配方下448找回6张缺陷，但新漏11张，其中10张为孔洞图；误报净少1张。没有证明448整体优于224。

| 尺寸 | FP / 300正常 | FN / 300缺陷 | 召回 | 误报率 | 三折平均AUROC |
|---|---:|---:|---:|---:|---:|
| 224 | 3 | 14 | 95.33% | 1.00% | 0.9943 |
| 448 | 2 | 19 | 93.67% | 0.67% | 0.9965 |

每折32个训练实物、8个内部验证、20个折外实物；两尺寸划分相同，seed42，调用原`experiment.fit_head`。独立初始化于ImageNet，冻结到layer3、微调layer4+FC，max35epoch、batch16、AdamW2e-4、patience7。阈值只用该折内部验证选定。原验证/测试图不参与，不能与旧测试95%直接比较；这不是CAE专家或PatchCore的新结果。

按实物配对bootstrap的召回差、误报率差和平衡准确率差95%区间均跨零；三折固定模型下的区间不含重新训练随机性。孔洞失败项与全部逐图清单均保留。模型分类的是整图，案例红框是真值标注而非模型定位输出。

## 入口

- `实验报告.html`：完整表格与典型案例，可下载后本地打开。
- `reports/motor_resolution_20261205/analysis/`：600行配对预测、找回/新增漏检/新增误报/消除误报清单、分组指标与审计。
- `reports/motor_resolution_20261205/dev_SIZE_foldN/held_predictions.csv`：要求交回的六份原始折外预测；同目录含内部验证预测、阈值冻结及访问审计。
- `resolution_development_20261205/dev_SIZE_foldN.log` 与 `training/training.csv`：六次原始日志与逐轮数字。
- `publication_provenance.json`：原文件与公开整理副本的SHA256映射；私人路径已去除。

## 运行和下载

这是既有完整Motor环境的续跑交接；原图和缓存不随本轮包分发。完整模型包包含六个训练head、六个完整ResNet18和必要ImageNet初始化权重；轻量包省略权重。原始执行状态中的LOCAL ONLY字段保留为历史记录，本次发布另获用户明确授权。此前本地跨数据集研究没有纳入本次公开包。

在原完整研究环境中，使用新的输出目录运行下列入口（六个size/fold组合见收到的“从这里开始.txt”）：

```bash
python resolution_development_20261205/run_resolution_audited.py --study-root PATH_TO_COMPLETE_MOTOR_STUDY --size 224 --fold 0 --out NEW_OUTPUT
```

归档路径字段以占位符替换，异地重新冻结协议时应保留本包原协议为历史证据；不能覆盖原结果。源GPU运行Python3.12.13、torch2.11.0+cu130、torchvision0.26.0+cu130、RTX5070 Laptop 8GB。具体环境、命令与限制见交接说明。

数据来源为固定revision的M2AD/Motor，预训练权重来自torchvision ImageNet；各自条件适用，不把仓库未确定的项目许可证套用于数据和权重。


## GitHub 目录中的复跑路径

归档中的目录叫`resolution_development_20261205`；GitHub内对应`experiments/motor_resolution_20261205`，固定研究输入依赖在相邻的`experiments/motor_unsup_20261205`。请指向已拥有原图和权重的完整研究目录，并指定全新输出目录。受Contributing约定约束，PR审查合并后才进入main。

[交接Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-resolution-224-448-20261205) · [六折指标与逐图结果](../../reports/motor_resolution_20261205/)
