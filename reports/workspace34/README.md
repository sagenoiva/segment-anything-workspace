# 全图重叠 SAM 与 12 类预测

本工作区使用 512 像素核心块加 64 像素上下文的 SAM 分割，解决原始
512 瓦片在接缝处直接截断对象的问题，再用
`workspace33_clean_12class/model/slca_multilevel_911.pt` 分类。

## 重叠分割

- 核心块大小：512×512
- 上下文：四周各 64 像素
- 内部 SAM 窗口：640×640
- 全图窗口：156 个
- 有效非空窗口：92 个
- SAM 模型：ViT-H
- `pred_iou_thresh`：0.7
- `stability_score_thresh`：0.4
- `points_per_side`：40
- `box_nms_thresh`：0.9
- `min_mask_region_area`：100
- `deoverlap_min_retention_ratio`：0.01

由于输入窗口本身已有 64 像素上下文，本次关闭 SAM 内部再裁剪层，
使用 40×40 的点阵维持约等于原 512 瓦片 32×32 加裁剪层的采样密度。

## 边界实例合并

- 每个窗口生成完整掩码。
- 掩码质心落在该窗口核心区域时，该掩码获得写回资格。
- 获得资格的完整掩码允许跨出核心区域。
- 多个窗口覆盖同一像素时，保留分类置信度更高的结果。
- 未被质心归属掩码覆盖的位置，使用核心区域分类结果兜底。

这样跨核心边界的对象由拥有其质心的窗口整块写回，不再直接沿 512
瓦片边界截断。

## 分类结果

- 已分类 SAM 掩码：23,772
- 获得写回资格的完整实例：15,394
- 全图尺寸：6,598×5,797
- 原始有效像素：17,567,488
- 覆盖有效像素：17,402,271
- 有效区覆盖率：99.06%
- 有效区平均置信度：61.88%

核心接缝两侧类别不一致率：

| 方向 | 接缝 | 非边界参考线 |
|---|---:|---:|
| 垂直 | 3.54% | 2.66% |
| 水平 | 3.14% | 2.69% |

接缝误差已经接近普通内部参考线，但仍存在少量真实类别变化或分类残差。

## 类别面积

| 类别 | 像素数 | 面积 km² |
|---|---:|---:|
| 1 | 5,884,080 | 903.97 |
| 2 | 1,241,211 | 190.69 |
| 3 | 2,469,293 | 379.36 |
| 4 | 203,405 | 31.25 |
| 5 | 187,055 | 28.74 |
| 7 | 1,832,294 | 281.50 |
| 8 | 3,531,134 | 542.49 |
| 9 | 558,459 | 85.80 |
| 10 | 1,256,455 | 193.03 |
| 11 | 179,081 | 27.51 |
| 12 | 49,891 | 7.67 |
| 13 | 9,913 | 1.52 |

面积按源栅格像元面积 153.63 平方米计算。

## 输出

- `full_prediction/full_predicted_classes_masked.tif`
- `full_prediction/full_confidence_masked.tif`
- `full_prediction/full_instance_ids_masked.tif`
- `full_prediction/valid_data_mask.tif`
- `full_prediction/full_class_map_masked.png`
- `full_prediction/full_overlay_60pct_masked.png`
- `full_prediction/full_prediction_panel_masked.png`
- `full_prediction/class_pixel_counts_masked.csv`
- `full_prediction/mask_probabilities.csv`
- `full_prediction/postprocess_summary.json`
