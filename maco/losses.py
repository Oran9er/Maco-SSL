import torch
import torch.nn.functional as F


def one_hot(y, n_cls):
    return F.one_hot(y, n_cls).movedim(-1, 1).float()


def dice_loss(prob, target, eps=1e-5):
    dims = (0,) + tuple(range(2, prob.dim()))
    inter = (prob * target).sum(dims)
    den = prob.sum(dims) + target.sum(dims)
    return 1 - ((2 * inter + eps) / (den + eps)).mean()


def sup_loss(logits, y, lam_dice=1.0):
    return F.cross_entropy(logits, y) + lam_dice * dice_loss(logits.softmax(1), one_hot(y, logits.shape[1]))


def sharpen(p, T):
    p = p ** (1.0 / T)
    return p / p.sum(1, keepdim=True)


def entropy(p):
    return -(p * torch.log(p + 1e-8)).sum(1)


def masked_mse(p, q, mask):
    d = ((p - q) ** 2).sum(1)
    return (d * mask).sum() / mask.sum().clamp(min=1.0)
