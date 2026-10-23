# SAM 遥感分类实验工作区

这是基于 Meta Segment Anything 和遥感影像开展的本地实验仓库。原上游项目的文档和示例已不再作为当前工作重点；本仓库保留可直接复用的实现代码，以及关键实验摘要。

## 保留内容

- `segment_anything/`：SAM 源码及本地修改，包括 mask decoder、predictor 等。
- `workspace1/`：主要实验代码，包括 AMG 数据构建、特征提取、MLP/SLCA/GAT/ResNet 训练、推理和制图脚本。
- `workspace2/`：TIFF 切块、ONNX AMG 和分块推理工具。
- `workspace3/`：早期聚类实验脚本。
- `workspace4/`：DINOv2 模型下载脚本。
- `workspace5/`：DINOv2 特征库与 KNN 实验脚本。
- `workspace6/`：SAM/RGB 特征库、KNN 推理和误差可视化脚本。
- `reports/`：阶段报告、关键模型指标和最终结果摘要。
- `img/`：本地遥感输入样本，未提交到 GitHub。

## 数据与模型

训练数据、切片输出、特征张量、预测栅格和模型权重体积较大，不进入 Git 仓库。模型权重可在需要时重新下载。

SAM ViT-H 官方权重下载地址：

<https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth>

用于练手的公开数据位于：

- `D:\DL_data\eurosat`
- `D:\DL_data\oxford-iiit-pet`

## 清理说明

旧实验目录中的 `.tif`、`.png`、`.npy`、`.npz`、`.pt`、`.pth`、ONNX 权重、预测表和临时导出现已视为可重建产物。代码与精简后的结果摘要保存在本仓库中。

## 环境

为减少文件数量，本地 `.venv` 已在清理时移除。需要运行时重新创建：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

依赖记录在 `requirements.txt`。原项目通过 `setup.py` 安装 `segment_anything` 包。
