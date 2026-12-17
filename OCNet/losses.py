"""Soft orthogonality and masked ridge reconstruction objectives.

Soft orthogonality follows Bansal et al. (NeurIPS 2018); ridge reconstruction
uses regularized least squares (Hoerl and Kennard, 1970).
"""
import torch
import torch.nn.functional as F


def orthogonal_losses(x_repr, y_repr, var_mask, ridge=1e-3, eps=1e-8):
    """Return (soft_orthogonality, reconstruction, normalized_residual).

    x_repr: [batch, channels, features]; y_repr: [batch, bases, features].
    Masked channels neither set the reconstruction target nor receive its loss.
    Feature rows are centered and normalized, giving channels equal weight.
    Reconstruction is averaged over retained channels per window, then batch.
    An all-masked window contributes zero to both auxiliary losses.
    """
    if ridge <= 0:
        raise ValueError('ridge must be positive')
    if x_repr.shape[-1] < 2 or y_repr.shape[1] < 1:
        raise ValueError('At least two features and one basis are required')
    dtype = torch.float64 if x_repr.dtype == torch.float64 else torch.float32
    # The solve is kept out of reduced precision, including under autocast.
    with torch.autocast(device_type=x_repr.device.type, enabled=False):
        x = x_repr.to(dtype)
        y = y_repr.to(dtype)
        x = F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=eps)
        y = F.normalize(y - y.mean(-1, keepdim=True), dim=-1, eps=eps)
        gram = y @ y.transpose(-1, -2)
        identity = torch.eye(y.shape[1], device=y.device, dtype=dtype)
        orth_per_window = (gram - identity).square().mean(dim=(-1, -2))
        # Solve only an S-by-S system; do not construct a D-by-D projector.
        cross = x @ y.transpose(-1, -2)
        coeff = torch.linalg.solve(gram + ridge * identity,
                                   cross.transpose(-1, -2)).transpose(-1, -2)
        residual = x - coeff @ y
        keep = ~var_mask.bool()
        counts = keep.sum(-1)
        reconstruction = (residual.square().sum(-1).masked_fill(~keep, 0).sum(-1)
                          / counts.clamp_min(1))
        orth_per_window = orth_per_window * (counts > 0).to(dtype)
        return orth_per_window.mean(), reconstruction.mean(), residual
