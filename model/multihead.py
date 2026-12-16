import torch
import torch.nn as nn
from head import Head

class MulitHeadAttention(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self,x):
        pass

def test():
    pass

if __name__ == "__main__":
    pass