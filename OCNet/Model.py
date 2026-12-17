# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from OCNet.Modules import Decoder_orth, Decoder_fore
from OCNet.losses import orthogonal_losses
from utils.embed import DataEmbedding
from utils.RevIN import RevIN


class Orthogonal_process(nn.Module):
    def __init__(self, input_len, pred_len, layer_num=3, d_model=4, dropout=0.05):
        super(Orthogonal_process, self).__init__()
        self.pred_len = pred_len
        self.layer_num = layer_num
        self.d_model = d_model

        self.Embed = DataEmbedding(input_len, d_model)

        self.decoders = [Decoder_orth(d_model, dropout)
                         for i in range(layer_num)]
        self.decoders = nn.ModuleList(self.decoders)

    def forward(self, x_repr, y, Var_Mask):
        B, L, S = y.shape
        y_repr = self.Embed(y).transpose(1, 2)  # B, S, D
        for decoder in self.decoders:
            y_repr = decoder(y_repr, x_repr, Var_Mask)

        return y_repr


class Decoder_process(nn.Module):
    def __init__(self, layer_num, d_model, patch_model, dropout=0.05):
        super(Decoder_process, self).__init__()
        self.layer_num = layer_num
        self.d_model = d_model
        self.patch_model = patch_model

        self.decoders = [Decoder_fore(patch_model, d_model, dropout)
                         for i in range(layer_num)]
        self.decoders = nn.ModuleList(self.decoders)

    def forward(self, x_out, x_in, y_repr, Var_Mask):
        B, V, P_out, D = x_out.shape
        for decoder in self.decoders:
            x_out = decoder(x_out, x_in, y_repr, Var_Mask)

        return x_out


class OCNet(nn.Module):
    def __init__(self, input_len, pred_len, enc_in, dec_in, patch_size,
                 layer_num, d_model, patch_model, dropout,  decoder_IN, projection_ridge=1e-3):
        super(OCNet, self).__init__()
        self.input_len = input_len
        self.pred_len = pred_len
        self.layer_num = layer_num
        self.enc_in = enc_in
        self.dec_in = dec_in
        self.patch_size = patch_size
        self.patch_model = patch_model
        self.d_model = d_model
        self.y_ini = nn.Parameter(0.5 * torch.randn(1, input_len, dec_in))
        self.Orthogonal_process = (
            Orthogonal_process(input_len, pred_len, layer_num, d_model, dropout))
        self.decoder_IN = decoder_IN
        if projection_ridge <= 0:
            raise ValueError("projection_ridge must be positive")
        self.projection_ridge = projection_ridge

        self.revin = RevIN()
        self.Embed_enc = nn.Linear(self.patch_size, self.patch_model)
        self.PE_enc = nn.Parameter(0.5 * torch.randn(
            1, 1, self.input_len // self.patch_size, self.patch_model))
        self.Embed_dec = nn.Linear(self.patch_size, self.patch_model)
        self.PE_dec = nn.Parameter(0.5 * torch.randn(
            1, 1, self.pred_len // self.patch_size, self.patch_model))

        self.Decoder_process = (
            Decoder_process(layer_num * 2, d_model, patch_model, dropout))
        self.proj = nn.Linear(self.patch_model, self.patch_size)

    def forward(self, x_in, x_repr, Var_Mask):
        if x_repr.ndim == 2:
            x_in = x_in.unsqueeze(0)  # B, L, V
            x_repr = x_repr.unsqueeze(0)  # B, V, D
            Var_Mask = Var_Mask.unsqueeze(0)  # B, V
        B, V, D = x_repr.shape
        y_ini = self.y_ini.expand(B, -1, -1).to(x_repr.device)

        # Acquire orthogonalized channels
        y_repr = self.Orthogonal_process(x_repr, y_ini, Var_Mask)  # B, S, D

        # Standard soft orthogonality and retained-channel reconstruction.
        orthogonal_loss, reconstruction_loss, _ = orthogonal_losses(
            x_repr, y_repr, Var_Mask, ridge=self.projection_ridge)

        # Prediction
        self.revin(x_in, 'stats')
        x_in = self.revin(x_in, 'norm')  # [B L_in V]
        x_in = x_in.contiguous().view(B, -1, self.patch_size, V).permute(0, 3, 1, 2)  # B, V, N, P
        x_enc = self.Embed_enc(x_in) + self.PE_enc.to(x_in.device)

        x_out_ini = torch.zeros([B, self.pred_len, V]).to(x_in.device)
        if self.decoder_IN:
            x_out_ini = self.revin(x_out_ini, 'norm')  # [B L_pred V]
        x_out_ini = x_out_ini.contiguous().view(B, -1, self.patch_size, V).permute(0, 3, 1, 2)  # B, V, N, P
        x_out_ini = self.Embed_dec(x_out_ini) + self.PE_dec.to(x_in.device)
        x_out_repr = self.Decoder_process(x_out_ini, x_enc, y_repr, Var_Mask)
        x_out = self.proj(x_out_repr).contiguous().view(B, V, -1).transpose(1, 2)
        x_out = self.revin(x_out, 'denorm')  # [B L_pred V]
        return x_out, y_repr, orthogonal_loss, reconstruction_loss
