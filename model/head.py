import torch.nn as nn
import torch

class Head(nn.Module):
    def __init__(self,d_model, d_head):
        super().__init__()
        self.d_model = d_model
        self.key = nn.Linear(d_model, d_head)
        self.query = nn.Linear(d_model, d_head)
        self.value = nn.Linear(d_model, d_head)
        self.dropout = nn.Dropout(0.1)
        self.softmax = nn.Softmax(-1)

    def forward(self,x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        attention = q @ k.transpose(-1,-2,)
        attention = attention / self.d_model**0.5
        attention = self.softmax(attention)
        out = attention @ v
        return self.dropout(out)

def test():
    head = Head(768,64)
    test_in = torch.randn(512, 768)
    out = head(test_in)
    print(out.shape)


if __name__ == "__main__":
    test()