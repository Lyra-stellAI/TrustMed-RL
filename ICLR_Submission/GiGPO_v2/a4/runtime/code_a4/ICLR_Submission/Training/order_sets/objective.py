"""A balanced, masked loss on one binary vector per decision."""
import torch
from torch.nn import functional as F


def set_loss(logits, target, complete):
    positive_count = target.sum(1)
    negative_count = (1 - target).sum(1)
    has_positive = positive_count.gt(0).float()
    has_negative = (complete & negative_count.gt(0)).float()
    pos_loss = (F.softplus(-logits) * target).sum(1) / positive_count.clamp_min(1)
    neg_loss = (F.softplus(logits) * (1 - target)).sum(1) / negative_count.clamp_min(1)
    bce = (has_positive * pos_loss + has_negative * neg_loss) / (has_positive + has_negative).clamp_min(1)
    relative_count_error = (logits.sigmoid().sum(1) - positive_count) / positive_count.clamp_min(1)
    size_loss = F.smooth_l1_loss(relative_count_error, torch.zeros_like(relative_count_error), reduction="none")
    return (bce + 0.10 * complete.float() * size_loss).mean()
