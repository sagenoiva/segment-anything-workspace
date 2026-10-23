import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from torch.utils.data import Dataset
from pathlib import Path

class MLP(nn.modules):
    def __init__(self,h,w,num_channels,num_classes):
        super().__init__()
        self.h=h
        self.w=w
        self.num_channels=num_channels
        self.num_classess=num_classes
        self.mlp=nn.Sequential(
            nn.Linear(num_channels,num_channels//2),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(num_channels//2,num_classes)
        )

    def forward(self, mask_token: torch.Tensor, mask_feature:torch.Tensor):
        """
        mask_token: [num_mask,token_dim]
        mask_feature: [num_mask,mask_dim]
        return: [num_mask,num_classes]
        """
        mask_concat=torch.cat([mask_token,mask_feature],dim=1)
        return self.mlp(mask_concat)

class Dataset(Dataset):
    def __init__(self,data_path:str):
        self.data_path=Path(data_path)
