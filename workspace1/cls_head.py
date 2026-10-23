import torch
from torch import nn

class ClsHead(nn.Module):
    def __init__(self,num_classes,num_mask_tokens:int=4,channel:int=32):
        super().__init__()
        self.MLP = nn.Sequential(
            nn.Linear(num_mask_tokens*channel, channel),
            nn.ReLU(),
            nn.Linear(channel, num_classes),
        )

    def forward(self,hyper_in:torch.Tensor)-> torch.Tensor:
        x=hyper_in.flatten(1)
        return self.MLP(x)