import itertools

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def predict_2d(model, vol, size, bs=16):
    Z, H, W = vol.shape
    x = torch.from_numpy(vol).float().cuda()[:, None]
    out = []
    for i in range(0, Z, bs):
        xi = F.interpolate(x[i:i + bs], size=(size, size), mode='bilinear', align_corners=False)
        p = model(xi, aux=False)['logits'].softmax(1)
        out.append(F.interpolate(p, size=(H, W), mode='bilinear', align_corners=False).argmax(1))
    return torch.cat(out).cpu().numpy().astype(np.uint8)


def _starts(size, patch, stride):
    s = list(range(0, size - patch + 1, stride))
    if s[-1] != size - patch:
        s.append(size - patch)
    return s


@torch.no_grad()
def predict_3d(model, vol, patch, stride, n_cls):
    orig = vol.shape
    pad = [(0, max(p - s, 0)) for s, p in zip(orig, patch)]
    vol = np.pad(vol, pad)
    x = torch.from_numpy(vol).float().cuda()[None, None]
    score = torch.zeros((n_cls,) + vol.shape, device='cuda')
    cnt = torch.zeros(vol.shape, device='cuda')
    for a, b, c in itertools.product(*[_starts(s, p, st) for s, p, st in zip(vol.shape, patch, stride)]):
        sl = (slice(a, a + patch[0]), slice(b, b + patch[1]), slice(c, c + patch[2]))
        score[(slice(None),) + sl] += model(x[(..., ) + sl], aux=False)['logits'].softmax(1)[0]
        cnt[sl] += 1
    pred = (score / cnt).argmax(0).cpu().numpy().astype(np.uint8)
    return pred[:orig[0], :orig[1], :orig[2]]


def predict_case(model, vol, cfg):
    if cfg['dims'] == 2:
        return predict_2d(model, vol, cfg['patch'][0])
    return predict_3d(model, vol, cfg['patch'], cfg['infer_stride'], cfg['n_cls'])
