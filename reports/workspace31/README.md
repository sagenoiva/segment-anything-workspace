# 清洗后的 1/2/3/7 分类数据集

本工作区基于 `workspace30_total_slca_hsi_911` 的 SAM 多层级 + 高光谱特征，
按新的类别规则重建训练数据，不重新提取 SAM 或高光谱特征。

## 过滤规则

1. 最终只保留类别 `1、2、3、7`
2. field1 和 field3 范围内的类别 `1、2、3` 全部删除
3. 类别 `11、12` 合并到类别 `7`
4. 类别 `6` 删除
5. 类别 `4、5、8、9、10、13` 删除

field1 和 field3 区域使用以下源数据重新栅格化确定：

- `F:\桌面\数据\filed1\filed1\filed1.shp`
- `F:\桌面\数据\field3-P1\10.20\10.20Part1.shp`
- `F:\桌面\数据\field3-P2\field3-P2\New_Shapefile.shp`
- `F:\桌面\数据\field3-P3\3033.shp`

区域掩膜分辨率为 10 米。标注面与 field1/field3 区域重叠达到 50% 时，
视为位于 field1/field3 内。

## 样本统计

| 项目 | 数量 |
|---|---:|
| 原始标注面 | 14,559 |
| 保留标注面 | 6,860 |
| 原始 AMG 样本 | 12,535 |
| 最终 AMG 样本 | 8,253 |
| 最终标注组 | 3,067 |
| 特征维度 | 16,016 |

最终类别分布：

| 类别 | 样本数 | 标注组 |
|---|---:|---:|
| 1 | 2,520 | 923 |
| 2 | 753 | 218 |
| 3 | 2,291 | 985 |
| 7 | 2,689 | 941 |

类别 7 的 2,689 个样本来自：

- 原类别 7：2,069 个
- 原类别 11：485 个
- 原类别 12：135 个

删除的 AMG 样本：

| 原因 | 样本数 |
|---|---:|
| field1/field3 中的类别 1 | 79 |
| field1/field3 中的类别 2 | 15 |
| field1/field3 中的类别 3 | 91 |
| 类别 4 | 214 |
| 类别 5 | 120 |
| 类别 6 | 726 |
| 类别 8 | 1,625 |
| 类别 9 | 984 |
| 类别 10 | 388 |
| 类别 13 | 40 |

## 9:1:1 划分

划分以标注组为单位，三集合之间没有样本或标注组重叠：

| 集合 | 样本数 | 比例 | 标注组 |
|---|---:|---:|---:|
| 训练集 | 6,602 | 79.995% | 2,455 |
| 验证集 | 825 | 9.996% | 306 |
| 测试集 | 826 | 10.008% | 306 |

逐类划分：

| 类别 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| 1 | 2,015 | 252 | 253 |
| 2 | 603 | 75 | 75 |
| 3 | 1,832 | 229 | 230 |
| 7 | 2,152 | 269 | 268 |

## 数据文件

- `dataset/multilevel_features.npz`
  - `features`
  - `labels`
  - `group_ids`
  - `mask_ids`
  - `tile_indices`
  - `tile_names`
  - `soft_labels`
  - `class_values=[1,2,3,7]`
- `dataset/multilevel_features.json`：特征维度与类别统计
- `splits/split_indices.npz`：训练、验证、测试样本索引
- `splits/group_split.csv`：逐类分组划分
- `splits/split_summary.csv`：三集合汇总
- `annotations/annotations_filtered.geojson`：过滤并重映射后的标注
- `annotations/field1_field3_region_mask.tif`：field1/field3 区域掩膜
- `dataset_summary.json`：完整构建记录

## 模型训练

使用本数据集训练新的 4 类 SAM 多层级 + 高光谱 SLCA 模型：

- 模型参数量：2,575,653
- 最佳轮数：15
- 实际训练轮数：47，之后早停
- 损失函数：类别加权交叉熵 + Focal Loss + Soft Dice
- 输入特征：16,016 维

掩码级结果：

| 集合 | 准确率 | 平衡准确率 | 宏 F1 |
|---|---:|---:|---:|
| 训练集 | 98.67% | 98.78% | 98.50% |
| 验证集 | 87.03% | 84.43% | 84.50% |
| 测试集 | **85.71%** | **82.57%** | **82.15%** |

测试集逐类 F1：

| 类别 | F1 |
|---|---:|
| 1 | 85.66% |
| 2 | 66.67% |
| 3 | 82.30% |
| 7 | 93.99% |

此结果是新的 4 类任务，不能与之前 13 类模型的准确率直接等价比较。

## 未标注瓦片预测

使用新模型预测与之前相同的 9 个北部、中部、南部未标注瓦片：

- 预测掩码：3,355 个
- 平均置信度：83.85%
- 类别 1：722 个掩码
- 类别 2：440 个掩码
- 类别 3：418 个掩码
- 类别 7：1,775 个掩码

![上中下未标注瓦片预测](unlabeled_prediction/unlabeled_top_middle_bottom_overview.png)

输出位于 `unlabeled_prediction/`：

- `unlabeled_top_middle_bottom_overview.png`
- `tiles/*_prediction_panel.png`
- `tiles/*_predicted_classes.tif`
- `tiles/*_confidence.tif`
- `mask_probabilities.csv`
- `prediction_summary.json`

## 复现

```powershell
.\.venv\Scripts\python.exe workspace1\build_workspace31_clean_1237_dataset.py
```
