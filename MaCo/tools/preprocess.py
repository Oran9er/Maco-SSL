"""
python tools/preprocess.py acdc  --raw ACDC/database/training --out data/ACDC
python tools/preprocess.py mmwhs --raw MM-WHS --out data/MMWHS
python tools/preprocess.py mnms  --raw MnM --csv MnM/211230_M&Ms_Dataset_information_diagnosis_opendataset.csv --out data/MnMs
LA (UA-MT h5) and BraTS19 (SSL4MIS h5, FLAIR / whole tumour) are used as distributed.
"""
import argparse
import csv
import glob
import os

import h5py
import numpy as np
import SimpleITK as sitk

MMWHS_LABELS = {205: 1, 420: 2, 421: 2, 500: 3, 550: 4, 600: 5, 820: 6, 850: 7}
MNMS_TO_ACDC = {1: 3, 2: 2, 3: 1}


def read(path):
    im = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(im), im.GetSpacing()


def zscore_clip(x):
    x = (x - x.mean()) / (x.std() + 1e-8)
    return np.clip(x, -3, 3).astype(np.float32)


def write_h5(path, image, label, spacing):
    with h5py.File(path, 'w') as h:
        h.create_dataset('image', data=image, compression='gzip')
        h.create_dataset('label', data=label.astype(np.uint8), compression='gzip')
        h.create_dataset('spacing', data=np.asarray(spacing, np.float32))


def save_2d_case(out, name, img, lab, spacing_xyz):
    img = zscore_clip(img.astype(np.float32))
    write_h5(os.path.join(out, 'volumes', f'{name}.h5'), img, lab, spacing_xyz[::-1])
    for z in range(img.shape[0]):
        with h5py.File(os.path.join(out, 'slices', f'{name}_slice_{z}.h5'), 'w') as h:
            h.create_dataset('image', data=img[z])
            h.create_dataset('label', data=lab[z].astype(np.uint8))


def acdc(args):
    os.makedirs(os.path.join(args.out, 'volumes'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'slices'), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(args.raw, 'patient*', 'patient*_frame??.nii.gz'))):
        img, sp = read(f)
        lab, _ = read(f.replace('.nii.gz', '_gt.nii.gz'))
        save_2d_case(args.out, os.path.basename(f)[:-7], img, lab, sp)


def mmwhs(args, margin=10):
    os.makedirs(args.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(args.raw, 'mr_*', 'mr_*_image.nii.gz'))):
        lab_f = f.replace('_image.nii.gz', '_label.nii.gz')
        if not os.path.exists(lab_f):
            continue
        img, sp = read(f)
        raw_lab, _ = read(lab_f)
        lab = np.zeros_like(raw_lab, np.uint8)
        for k, v in MMWHS_LABELS.items():
            lab[raw_lab == k] = v
        nz = np.nonzero(lab)
        sl = tuple(slice(max(a.min() - margin, 0), min(a.max() + margin + 1, s)) for a, s in zip(nz, lab.shape))
        img, lab = img[sl].astype(np.float32), lab[sl]
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        name = os.path.basename(f).replace('_image.nii.gz', '')
        write_h5(os.path.join(args.out, f'{name}.h5'), img.transpose(2, 1, 0), lab.transpose(2, 1, 0), sp)


def mnms(args):
    os.makedirs(os.path.join(args.out, 'volumes'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'slices'), exist_ok=True)
    rows = list(csv.DictReader(open(args.csv)))
    vendors = []
    for r in rows:
        code = r['External code']
        found = glob.glob(os.path.join(args.raw, '**', code, f'{code}_sa_gt.nii.gz'), recursive=True)
        if not found:
            continue
        img4, sp = read(found[0].replace('_sa_gt', '_sa'))
        lab4, _ = read(found[0])
        for phase in ('ED', 'ES'):
            t = int(r[phase])
            lab = np.zeros_like(lab4[t], np.uint8)
            for k, v in MNMS_TO_ACDC.items():
                lab[lab4[t] == k] = v
            save_2d_case(args.out, f'{code}_frame{phase}', img4[t], lab, sp[:3])
        vendors.append((code, r['Vendor']))
    with open(os.path.join(args.out, 'vendors.csv'), 'w') as f:
        f.write('case,group\n' + ''.join(f'{c},{v}\n' for c, v in vendors))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['acdc', 'mmwhs', 'mnms'])
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--csv')
    a = ap.parse_args()
    {'acdc': acdc, 'mmwhs': mmwhs, 'mnms': mnms}[a.dataset](a)
