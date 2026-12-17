import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.BatchNorm1d(in_dim), nn.ReLU(inplace=True),
                                 nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def flatten_pixels(z):
    return z.movedim(1, -1).reshape(-1, z.shape[1])


def sample_pixels(y, n_cls, n_per_class):
    idx = []
    for c in range(n_cls):
        pos = (y == c).nonzero(as_tuple=True)[0]
        if pos.numel() > n_per_class:
            pos = pos[torch.randperm(pos.numel(), device=pos.device)[:n_per_class]]
        idx.append(pos)
    return torch.cat(idx)


class AdaptivePrototypeLearning(nn.Module):
    def __init__(self, n_cls, dim=64, m=0.99, beta=5.0, tau=0.1, adaptive_update=True, adaptive_weight=True,
                 min_pixels=10):
        super().__init__()
        self.n_cls, self.m, self.beta, self.tau = n_cls, m, beta, tau
        self.adaptive_update, self.adaptive_weight, self.min_pixels = adaptive_update, adaptive_weight, min_pixels
        self.register_buffer('bank', torch.zeros(n_cls, dim))
        self.register_buffer('ready', torch.zeros(n_cls, dtype=torch.bool))
        self.register_buffer('var', torch.zeros(n_cls))
        self.register_buffer('eta', torch.zeros(n_cls))

    @torch.no_grad()
    def update(self, z, y):
        for c in range(self.n_cls):
            zc = z[y == c]
            if zc.shape[0] < self.min_pixels:
                continue
            p = zc.mean(0)
            var = ((zc - p) ** 2).sum(1).mean()
            eta = self.m * torch.exp(-self.beta * var) if self.adaptive_update else torch.tensor(self.m)
            self.var[c], self.eta[c] = var, eta
            if not self.ready[c]:
                self.bank[c], self.ready[c] = p, True
            else:
                self.bank[c] = (1 - eta) * self.bank[c] + eta * p

    def forward(self, z, y):
        keep = (y >= 0) & self.ready[y.clamp(min=0)]
        z, y = z[keep], y[keep]
        if y.numel() == 0:
            return z.sum() * 0
        logits = z @ F.normalize(self.bank, dim=1).t() / self.tau
        logits = logits.masked_fill(~self.ready[None], float('-inf'))
        loss = F.cross_entropy(logits, y, reduction='none')
        if self.adaptive_weight:
            loss = loss * torch.exp(-self.beta * self.var)[y]
        return loss.mean()
