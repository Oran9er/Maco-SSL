import json

import numpy as np
import torch
from scipy import ndimage


def load_prior(path, variant='anatomical'):
    with open(path) as f:
        d = json.load(f)
    A = np.asarray(d['matrix'], dtype=np.float32)
    C = A.shape[0]
    if variant == 'uniform':
        A = np.ones((C, C), np.float32)
    elif variant == 'binary':
        A = (A >= 0.5).astype(np.float32)
        A[0, 1:] = A[1:, 0] = d.get('background', 0.25)
    elif variant.startswith('random'):
        rng = np.random.default_rng(int(variant.split('_')[-1]) if '_' in variant else 0)
        perm = np.concatenate([[0], 1 + rng.permutation(C - 1)])
        A = A[np.ix_(perm, perm)]
    elif variant.startswith('noisy'):
        rng = np.random.default_rng(0)
        fg = [(i, j) for i in range(1, C) for j in range(i + 1, C)]
        for k in rng.choice(len(fg), max(1, round(0.25 * len(fg))), replace=False):
            i, j = fg[k]
            A[i, j] = A[j, i] = 1.0 - A[i, j]
    np.fill_diagonal(A, 1.0)
    return torch.from_numpy(A)


def data_driven_prior(labels, n_cls, background=0.25):
    """labels: iterable of label arrays, one per labelled slice (2D) or volume (3D)."""
    hits = np.zeros((n_cls, n_cls))
    n = 0
    for lab in labels:
        n += 1
        st = ndimage.generate_binary_structure(lab.ndim, 1)
        present = [c for c in range(1, n_cls) if (lab == c).any()]
        for i in present:
            dil = ndimage.binary_dilation(lab == i, st)
            for j in present:
                if j != i and (dil & (lab == j)).any():
                    hits[i, j] += 1
    A = hits / max(n, 1)
    A = np.maximum(A, A.T)
    A[0, :] = A[:, 0] = background
    np.fill_diagonal(A, 1.0)
    return A


def save_prior(path, A, classes, background=0.25):
    with open(path, 'w') as f:
        json.dump({'classes': classes, 'background': background,
                   'matrix': np.round(np.asarray(A), 3).tolist()}, f, indent=1)
