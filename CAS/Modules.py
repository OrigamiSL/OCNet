import torch
import torch.nn as nn
import torch.nn.functional as F

def GEGLU(x):
    x, gate = x.chunk(2, dim=-1)
    return x * F.gelu(gate)

class CAS_MLP(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(CAS_MLP, self).__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, 2 * d_model)
        self.linear2 = nn.Linear(d_model, d_model)

    def forward(self, x):  # B, V, D
        x = self.norm1(x)
        z = x.clone()
        z = GEGLU(self.linear1(z))
        x = x + self.dropout(self.linear2(z))
        return self.norm2(x)
