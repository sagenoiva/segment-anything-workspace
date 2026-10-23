import os

os.environ['GITHUB_TOKEN'] = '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'

import torch

# 3. 加载模型
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
model.eval()

print("DINOv2 ViT-L/14 模型加载成功！")

model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
model.eval()

print("DINOv2 ViT-L/14 模型加载成功！")