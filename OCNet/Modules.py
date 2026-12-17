import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def GEGLU(x):
    x, gate = x.chunk(2, dim=-1)
    return x * F.gelu(gate)


class Attn_Varlevel(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(Attn_Varlevel, self).__init__()
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)

        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, Var_Mask):
        B, S, D = queries.shape
        _, V, _ = keys.shape
        scale = 1. / math.sqrt(D)

        queries = self.query_projection(queries)
        keys = self.key_projection(keys)
        values = self.value_projection(values)

        scores = torch.einsum("bsd,bvd->bsv", queries, keys)  # [B S V]
        mask = Var_Mask.bool().unsqueeze(1).expand(B, S, V)
        all_masked = mask.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(mask, -torch.inf)
        # Zero attention for fully excluded windows, without softmax NaNs.
        scores = scores.masked_fill(all_masked, 0)

        attn = self.dropout(torch.softmax(scale * scores, dim=-1))
        attn = attn.masked_fill(mask, 0)  # [B S V]
        out = torch.einsum("bsv,bvd->bsd", attn, values)  # [B S D]

        return self.out_projection(out).masked_fill(all_masked, 0)  # [B S D]


class Attn_Patchlevel(nn.Module):
    def __init__(self, patch_model, dropout=0.1):
        super(Attn_Patchlevel, self).__init__()
        self.query_projection = nn.Linear(patch_model, patch_model)
        self.key_projection = nn.Linear(patch_model, patch_model)
        self.value_projection = nn.Linear(patch_model, patch_model)

        self.out_projection = nn.Linear(patch_model, patch_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        B, V, P_out, D = queries.shape
        _, _, P_in, _ = keys.shape
        scale = 1. / math.sqrt(D)

        queries = self.query_projection(queries)
        keys = self.key_projection(keys)
        values = self.value_projection(values)

        scores = torch.einsum("bvod,bvid->bvoi", queries, keys)  # [B V P_out P_in]

        attn = self.dropout(torch.softmax(scale * scores, dim=-1))  # [B V P_out P_in]
        out = torch.einsum("bvoi,bvid->bvod", attn, values)  # [B V P_out D]

        return self.out_projection(out)  # [B V P_out D]


class Attn_Ortholevel(nn.Module):
    def __init__(self, patch_model, d_model, dropout=0.1):
        super(Attn_Ortholevel, self).__init__()
        self.query_projection = nn.Linear(patch_model, patch_model)
        self.key_projection = nn.Linear(d_model, patch_model)
        self.value_projection = nn.Linear(d_model, patch_model)

        self.out_projection = nn.Linear(patch_model, patch_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, Var_Mask):
        B, V, P_out, D = queries.shape
        _, S, _, _ = keys.shape
        scale = 1. / math.sqrt(D)

        queries = self.query_projection(queries).transpose(1, 2)
        keys = self.key_projection(keys).transpose(1, 2)
        values = self.value_projection(values).transpose(1, 2)

        scores = torch.einsum("bpvd,bpsd->bpvs", queries, keys)  # [B P_out V S]

        attn = self.dropout(torch.softmax(scale * scores, dim=-1))  # [B P_out V S]
        out = torch.einsum("bpvs,bpsd->bpvd", attn, values)  # [B P_out V D]

        out = self.out_projection(out).transpose(1, 2)
        # Mask after output projection so its bias cannot leak into exclusions.
        return out.masked_fill(Var_Mask.bool().unsqueeze(-1).unsqueeze(-1), 0)


class Decoder_orth(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(Decoder_orth, self).__init__()
        self.attn = Attn_Varlevel(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.linear2 = nn.Linear(2 * d_model, d_model)

    def forward(self, x, y, Var_Mask):
        B, S, D = x.shape
        attn_x = self.attn(x, y, y, Var_Mask)
        x = self.norm1(x + self.dropout(attn_x))

        z = x.clone()
        z = GEGLU(self.linear1(z))
        x = x + self.dropout(self.linear2(z))
        x = self.norm2(x)

        return x


class Decoder_fore(nn.Module):
    def __init__(self, patch_model, d_model, dropout=0.1):
        super(Decoder_fore, self).__init__()
        self.attn_p = Attn_Patchlevel(patch_model, dropout)
        self.attn_o = Attn_Ortholevel(patch_model, d_model, dropout)
        self.norm1 = nn.LayerNorm(patch_model)
        self.norm2 = nn.LayerNorm(patch_model)
        self.norm3 = nn.LayerNorm(patch_model)
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(patch_model, 4 * patch_model)
        self.linear2 = nn.Linear(2 * patch_model, patch_model)

    def forward(self, x_out, x_in, y_repr, Var_Mask):
        B, V, P_out, D = x_out.shape
        _, S, _ = y_repr.shape
        y_repr = y_repr.unsqueeze(2).expand(-1, -1, P_out, -1)
        attn_x_p = self.attn_p(x_out, x_in, x_in)
        x_out = self.norm1(x_out + self.dropout(attn_x_p))
        attn_x_o = self.attn_o(x_out, y_repr, y_repr, Var_Mask)
        shared_update = self.norm2(x_out + self.dropout(attn_x_o))
        # Preserve the exact local path for excluded channels, including norms.
        excluded = Var_Mask.bool().unsqueeze(-1).unsqueeze(-1)
        x_out = torch.where(excluded, x_out, shared_update)

        z = x_out.clone()
        z = GEGLU(self.linear1(z))
        x_out = x_out + self.dropout(self.linear2(z))
        x_out = self.norm3(x_out)

        return x_out
