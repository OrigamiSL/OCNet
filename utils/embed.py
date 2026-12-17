import torch
import torch.nn as nn

import math



class TokenEmbedding(nn.Module):
    def __init__(self, input_len, d_model):
        super(TokenEmbedding, self).__init__()
        self.tokenConv = nn.Conv1d(in_channels=input_len, out_channels=d_model, kernel_size=1, padding=0)

    def forward(self, x):  # B, L, V
        x = self.tokenConv(x)  # B, D, V
        return x


class DataEmbedding(nn.Module):
    def __init__(self, input_len, d_model):
        super(DataEmbedding, self).__init__()
        self.value_embedding = TokenEmbedding(input_len=input_len, d_model=d_model)

    def forward(self, x):
        x = self.value_embedding(x)
        return x
