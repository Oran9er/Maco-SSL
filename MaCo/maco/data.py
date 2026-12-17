import glob
import os
import random

import h5py
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset


def read_ids(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def split_path(cfg, name):
    return os.path.join(cfg['split_dir'], f'{name}.txt')


def acdc_slice_files(root, ids):
    return sorted(f for pid in ids for f in glob.glob(os.path.join(root, 'slices', f'{pid}_frame*_slice_*.h5')))


def case_files(cfg, ids):
    d = cfg['data']
    if cfg['dims'] == 2:
        return [(os.path.basename(f)[:-3], f) for pid in ids
                for f in sorted(glob.glob(os.path.join(d['root'], 'volumes', f'{pid}_frame*.h5')))]
    return [(i, d['path_fmt'].format(root=d['root'], id=i)) for i in ids]


def weak_aug_2d(img, lab):
    if random.random() > 0.5:
        k = np.random.randint(4)
        img, lab = np.rot90(img, k), np.rot90(lab, k)
        ax = np.random.randint(2)
        img, lab = np.flip(img, ax), np.flip(lab, ax)
    elif random.random() > 0.5:
        a = np.random.uniform(-20, 20)
        img = ndimage.rotate(img, a, order=1, reshape=False)
        lab = ndimage.rotate(lab, a, order=0, reshape=False)
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def resize_2d(img, lab, size):
    h, w = img.shape
    img = ndimage.zoom(img, (size / h, size / w), order=1)
    lab = ndimage.zoom(lab, (size / h, size / w), order=0) if lab is not None else None
    return img, lab


class SliceDataset(Dataset):
    def __init__(self, root, ids, size=256):
        self.files, self.size = acdc_slice_files(root, ids), size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with h5py.File(self.files[i], 'r') as h:
            img, lab = h['image'][:].astype(np.float32), h['label'][:].astype(np.uint8)
        img, lab = weak_aug_2d(img, lab)
        img, lab = resize_2d(img, lab, self.size)
        return torch.from_numpy(img)[None].float(), torch.from_numpy(lab.astype(np.int64))


def random_crop_3d(img, lab, patch):
    pad = [((p - s) // 2 + 1,) * 2 if s < p else (0, 0) for s, p in zip(img.shape, patch)]
    img, lab = np.pad(img, pad), np.pad(lab, pad)
    st = [np.random.randint(0, s - p + 1) for s, p in zip(img.shape, patch)]
    sl = tuple(slice(a, a + p) for a, p in zip(st, patch))
    return img[sl], lab[sl]


def weak_aug_3d(img, lab):
    k = np.random.randint(4)
    img, lab = np.rot90(img, k, (0, 1)), np.rot90(lab, k, (0, 1))
    for ax in range(3):
        if random.random() > 0.5:
            img, lab = np.flip(img, ax), np.flip(lab, ax)
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


class VolumeDataset(Dataset):
    def __init__(self, cfg, ids):
        self.files = [p for _, p in case_files(cfg, ids)]
        self.patch = cfg['patch']

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with h5py.File(self.files[i], 'r') as h:
            img, lab = h['image'][:].astype(np.float32), h['label'][:].astype(np.uint8)
        img, lab = random_crop_3d(img, lab, self.patch)
        img, lab = weak_aug_3d(img, lab)
        return torch.from_numpy(img)[None].float(), torch.from_numpy(lab.astype(np.int64))


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def build_loaders(cfg, ratio):
    lab_ids = read_ids(split_path(cfg, f'labeled_{ratio}'))
    unl_ids = read_ids(split_path(cfg, f'unlabeled_{ratio}'))
    if cfg['dims'] == 2:
        make = lambda ids: SliceDataset(cfg['data']['root'], ids, cfg['patch'][0])
    else:
        make = lambda ids: VolumeDataset(cfg, ids)
    kw = dict(num_workers=cfg.get('workers', 4), pin_memory=True, drop_last=True, shuffle=True)
    return (infinite(DataLoader(make(lab_ids), batch_size=cfg['batch_l'], **kw)),
            infinite(DataLoader(make(unl_ids), batch_size=cfg['batch_u'], **kw)))


def strong_aug(x, dims):
    B = x.shape[0]
    shape = (B,) + (1,) * (x.dim() - 1)
    red = tuple(range(1, x.dim()))
    mean, std = x.mean(red, keepdim=True), x.std(red, keepdim=True)
    contrast = torch.empty(shape, device=x.device).uniform_(0.75, 1.25)
    bright = torch.empty(shape, device=x.device).uniform_(-0.2, 0.2)
    x = (x - mean) * contrast + mean + bright * std
    if dims == 2:
        lo, hi = x.amin(red, keepdim=True), x.amax(red, keepdim=True)
        gamma = torch.exp(torch.empty(shape, device=x.device).uniform_(np.log(0.7), np.log(1.5)))
        x = ((x - lo) / (hi - lo + 1e-6)) ** gamma * (hi - lo) + lo
    else:
        x = x + torch.randn_like(x) * 0.1 * std
    return x
