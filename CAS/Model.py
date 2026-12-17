# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from CAS.Modules import CAS_MLP
from utils.embed import DataEmbedding
from utils.RevIN import RevIN


class Encoder_process(nn.Module):
    def __init__(self, input_len, layer_num, d_model, dropout):
        super(Encoder_process, self).__init__()
        self.input_len = input_len
        self.layer_num = layer_num
        self.d_model = d_model

        self.Embed = DataEmbedding(input_len, d_model)

        self.encoders = [CAS_MLP(d_model, dropout)
                         for _ in range(layer_num)]
        self.encoders = nn.ModuleList(self.encoders)

    def forward(self, x):
        x_enc = self.Embed(x).transpose(1, 2)  # B, D, V-->B, V, D
        for mlp in self.encoders:
            x_enc = mlp(x_enc)
        x_repr = x_enc.clone()
        return x_repr


class CAS_model(nn.Module):
    def __init__(self, input_len, enc_in, layer_num,
                 d_model, dropout):
        super(CAS_model, self).__init__()
        self.input_len = input_len
        self.layer_num = layer_num
        self.d_model = d_model

        self.revin = RevIN()
        self.Encoder_process = (
            Encoder_process(input_len, layer_num, d_model, dropout))
        self.proj = nn.Linear(d_model, enc_in)

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        B, _, V = x.shape
        self.revin(x, 'stats')
        x_enc = self.revin(x, 'norm')  # [B Lin V]
        x_repr = self.Encoder_process(x_enc)  # B, V, D
        x_class = self.proj(x_repr)  # B, V, enc_in
        return x_repr, x_class
