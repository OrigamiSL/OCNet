"""Window-dependent sharing selection from channel-identity logits."""
import torch


def sharing_mask(logits, gamma=0.8):
    """Return correct-identity confidence and a Boolean exclusion mask.

    logits: [batch, channels, channels]. True means excluded from contributing
    to the public representations and from receiving their shared increment.
    """
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    if logits.ndim != 3 or logits.shape[-2] != logits.shape[-1]:
        raise ValueError("logits must have shape [batch, channels, channels]")
    scores = torch.softmax(logits, dim=-1).diagonal(dim1=-2, dim2=-1)
    return scores, scores > gamma
