import math
from collections import deque

import numpy as np
import torch


def sigmoid_rampup(it, length):
    if length == 0:
        return 1.0
    t = np.clip(it / length, 0.0, 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


def consistency_weight(it, cfg):
    lo, hi = cfg['con_weight']
    return lo + (hi - lo) * sigmoid_rampup(it, cfg['con_rampup'])


def entropy_threshold(it, cfg):
    lo, hi = cfg['entropy_thresh']
    return lo + (hi - lo) * min(it / cfg['max_iter'], 1.0)


def learning_rate(it, cfg):
    base, warm, period = cfg['lr'], cfg['warmup'], cfg['restart_period']
    if it < warm:
        return base * (it + 1) / warm
    t = (it - warm) % period
    return 0.5 * base * (1 + math.cos(math.pi * t / period))


class DynamicTrigger:
    def __init__(self, mode='dynamic', thresh=0.6, ramp=5000):
        self.mode, self.thresh, self.ramp, self.start = mode, thresh, ramp, None

    def __call__(self, it, mask_rate):
        if self.mode == 'none':
            return 1.0
        if self.mode == 'sigmoid':
            return sigmoid_rampup(it, self.ramp)
        if self.start is None and mask_rate > self.thresh:
            self.start = it
        return 0.0 if self.start is None else min(1.0, (it - self.start) / self.ramp)


class PairWeight:
    def __init__(self, n_cls, window=100, mode='full'):
        self.n_cls, self.mode = n_cls, mode
        self.hist = deque(maxlen=window)

    @torch.no_grad()
    def update(self, pred, gt):
        C = self.n_cls
        cm = torch.bincount((gt * C + pred).flatten(), minlength=C * C).view(C, C)
        self.hist.append(cm.float())

    @torch.no_grad()
    def __call__(self, pseudo, mask):
        C = self.n_cls
        if self.mode == 'none':
            return None
        w = torch.ones(C, C, device=pseudo.device)
        if self.mode in ('full', 'pop'):
            cnt = torch.bincount(pseudo[mask], minlength=C).float()
            w = w * (cnt[:, None] + cnt[None, :]) / pseudo.numel()
        if self.mode in ('full', 'conf') and self.hist:
            cm = torch.stack(list(self.hist)).sum(0).to(w.device)
            n = cm.sum(1)
            err = (cm + cm.t()) / (n[:, None] + n[None, :]).clamp(min=1.0)
            err.fill_diagonal_(0)
            w = w / (1 + err)
        return w


@torch.no_grad()
def ema_update(teacher, student, alpha):
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(alpha).add_(s.detach(), alpha=1 - alpha)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)
