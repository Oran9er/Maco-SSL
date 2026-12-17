import torch
import torch.nn as nn
import torch.nn.functional as F


def static_weights(prior):
    eye = torch.eye(prior.shape[0], device=prior.device, dtype=prior.dtype)
    return eye + prior + 0.5 * prior @ prior


def class_prototypes(feat, prob, eps=1e-6):
    f = feat.flatten(2)
    p = prob.flatten(2)
    num = torch.einsum('bcn,bdn->cd', p, f)
    return num / (p.sum((0, 2))[:, None] + eps)


class GAT(nn.Module):
    def __init__(self, in_dim, hidden=64, heads=4, slope=0.2):
        super().__init__()
        self.heads, self.hidden, self.slope = heads, hidden, slope
        self.W = nn.Linear(in_dim, hidden * heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, hidden))
        self.a_dst = nn.Parameter(torch.empty(heads, hidden))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, v):
        h = self.W(v).view(-1, self.heads, self.hidden)
        src = (h * self.a_src).sum(-1).t()
        dst = (h * self.a_dst).sum(-1).t()
        e = F.leaky_relu(src[:, :, None] + dst[:, None, :], self.slope)
        return F.softmax(e, dim=-1).mean(0)


class GraphPathModeling(nn.Module):
    def __init__(self, feat_dim, prior, hidden=64, heads=4, slope=0.2, margin=0.3):
        super().__init__()
        self.gat = GAT(feat_dim, hidden, heads, slope)
        self.register_buffer('prior', prior.float())
        self.register_buffer('w_static', static_weights(prior.float()))
        self.margin = margin

    def forward(self, feat, prob, pair_w=None):
        A = self.gat(class_prototypes(feat, prob))
        S = F.normalize(A, dim=1) @ F.normalize(self.prior, dim=1).t()
        hinge = F.relu(S - S.diag()[:, None] + self.margin)
        w = self.w_static if pair_w is None else self.w_static * pair_w
        C = A.shape[0]
        off = ~torch.eye(C, dtype=torch.bool, device=A.device)
        return (w * hinge)[off].sum() / (C * (C - 1)), A.detach()
