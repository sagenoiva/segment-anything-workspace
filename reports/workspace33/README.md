# 12 类模型结构复跑对比

所有模型均使用完全相同的 `workspace33_clean_12class` 数据、
9:1:1 标注组隔离索引和 12 个类别。

## 复跑模型

- Multi-level SLCA：2 个随机种子
- Query Token SLCA：1 个随机种子
- Plain MLP：1 个随机种子
- Sparse GAT：3 个随机种子
- ResNet50 + HSI：1 个随机种子
- ResNet50 only：1 个随机种子
- Fine-tuned ResNet50 + HSI：微调 layer4 和分类头
- Fine-tuned ResNet50 only：微调 layer4 和分类头

## 平均结果

| 模型 | 种子数 | 验证宏 F1 | 测试准确率 | 测试平衡准确率 | 测试宏 F1 | 合并耕地 F1 |
|---|---:|---:|---:|---:|---:|---:|
| SLCA | 2 | **67.51%** | 70.27% | **58.48%** | 57.10% | 87.93% |
| Plain MLP | 1 | 62.52% | 70.83% | 58.42% | **58.57%** | 88.22% |
| Query Token | 1 | 59.38% | 65.40% | 47.86% | 49.58% | 83.97% |
| GAT | 3 | 57.17% | **73.15%** | 57.81% | 57.66% | **89.05%** |
| ResNet50 + HSI | 1 | 55.44% | 62.05% | 47.25% | 46.02% | 85.69% |
| ResNet50 only | 1 | 54.09% | 62.05% | 48.20% | 49.72% | 85.44% |
| ResNet50-finetuned + HSI | 1 | 50.81% | 62.13% | 45.48% | 46.05% | 85.05% |
| ResNet50-finetuned only | 1 | 44.27% | 58.18% | 41.27% | 43.04% | 80.42% |

GAT 相比 SLCA 种子均值：

- 测试准确率提高 2.88 个百分点
- 测试平衡准确率下降 0.66 个百分点
- 测试宏 F1 提高 0.55 个百分点
- 合并 1/2/3 耕地 F1 提高 1.11 个百分点
- 验证宏 F1 下降 10.34 个百分点

## 结论

GAT 在当前独立测试集上取得了最高平均准确率和最高合并耕地 F1，但优势不大，
而且验证集宏 F1 明显低于 SLCA。验证集与测试集的排序不一致，说明当前结果对
数据划分和类别分布仍然敏感。

Query Token 没有改善，反而出现明显退化。普通 MLP 与 SLCA 的测试结果接近，
说明增加 Query Token 或 SLCA 融合结构本身并不能自动带来稳定提升。

冻结的 ImageNet ResNet50 特征同样明显落后于 SAM。ResNet50+HSI 的测试宏
F1 只有 46.02%，ResNet50-only 为 49.72%。这说明在当前的掩码级小样本任务上，
ImageNet 分类特征与遥感地物类别的域差异较大，不能简单替代 SAM 的密集空间特征。

进一步微调 ResNet50 的 `layer4` 和分类头后，ResNet50+HSI 的测试宏 F1 仍为
46.05%，几乎没有变化；ResNet50-only 下降到 43.04%。当前微调方式没有解决
ImageNet 特征与遥感对象分类之间的域差异。

因此目前不能确认 GAT 是稳定最优结构。更可靠的下一步是：

1. 使用更多独立空间块测试 GAT 与 SLCA；
2. 固定验证集选择规则，避免根据测试集挑模型；
3. 若部署优先考虑合并耕地，可用 GAT；若要求各类别均衡，SLCA 和 MLP 更稳。

## 文件

- `comparison_by_run.csv`：每次训练结果
- `comparison_mean.csv`：各结构均值
- `../gat_model/`：GAT 种子 42
- `../gat_model_seed43/`：GAT 种子 43
- `../gat_model_seed44/`：GAT 种子 44
- `../querytoken_model/`：Query Token 模型
- `../mlp_baseline/`：普通 MLP
- `../model/`：SLCA 种子 42
- `../model_seed43/`：SLCA 种子 43
- `../resnet_features/`：ResNet50 三层掩码特征
- `../resnet_hsi_model/`：ResNet50 + 高光谱模型
- `../resnet_only_model/`：ResNet50-only 模型
- `../resnet50_finetuned_hsi/`：微调 ResNet50 + HSI
- `../resnet50_finetuned_only/`：微调 ResNet50-only
