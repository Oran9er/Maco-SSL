import itertools

import numpy as np
from medpy import metric
from scipy import ndimage


def binary_metrics(pred, gt, spacing):
    if gt.sum() == 0 and pred.sum() == 0:
        return dict(dsc=np.nan, jc=np.nan, hd95=np.nan, asd=np.nan)
    if pred.sum() == 0 or gt.sum() == 0:
        return dict(dsc=0.0, jc=0.0, hd95=np.nan, asd=np.nan)
    return dict(dsc=metric.binary.dc(pred, gt), jc=metric.binary.jc(pred, gt),
                hd95=metric.binary.hd95(pred, gt, voxelspacing=spacing),
                asd=metric.binary.asd(pred, gt, voxelspacing=spacing))


def case_metrics(pred, gt, n_cls, spacing):
    return {c: binary_metrics(pred == c, gt == c, spacing) for c in range(1, n_cls)}


def n_components(mask):
    return ndimage.label(mask, ndimage.generate_binary_structure(mask.ndim, mask.ndim))[1]


def n_holes(mask2d):
    lab, n = ndimage.label(~mask2d, ndimage.generate_binary_structure(2, 1))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    return n - len(border)


def touches(a, b):
    return bool((ndimage.binary_dilation(a, ndimage.generate_binary_structure(a.ndim, 1)) & b).any())


def betti0_error(pred, gt, n_cls):
    return float(np.mean([abs(n_components(pred == c) - n_components(gt == c)) for c in range(1, n_cls)]))


def adjacency_violations(pred, gt, n_cls):
    v = 0
    for i, j in itertools.combinations(range(1, n_cls), 2):
        if touches(pred == i, pred == j) and not touches(gt == i, gt == j):
            v += 1
    return v


def topology_2d_stack(pred, gt, n_cls, myo=2):
    """ACDC: per-slice Betti-0 error, myocardial ring-break rate and adjacency-violation rate."""
    b0, rings, breaks, viol, n = [], 0, 0, 0, 0
    for p, g in zip(pred, gt):
        if g.sum() == 0:
            continue
        n += 1
        b0.append(betti0_error(p, g, n_cls))
        if n_components(g == myo) == 1 and n_holes(g == myo) == 1:
            rings += 1
            breaks += int(not (n_components(p == myo) == 1 and n_holes(p == myo) == 1))
        viol += int(adjacency_violations(p, g, n_cls) > 0)
    return dict(betti0=float(np.mean(b0)) if b0 else np.nan, ring_breaks=breaks, rings=rings,
                adj_violation_slices=viol, slices=n)


def topology_3d(pred, gt, n_cls):
    return dict(betti0=betti0_error(pred, gt, n_cls), adj_violations=adjacency_violations(pred, gt, n_cls))
