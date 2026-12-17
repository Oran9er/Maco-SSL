import argparse
import csv
import os

import numpy as np
import torch

from maco.data import case_files, read_ids, split_path
from maco.inference import predict_case
from maco.metrics import case_metrics, topology_2d_stack, topology_3d
from maco.networks import build_model
from train import load_cfg, read_case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--weights', default='model', choices=['model', 'teacher'])
    ap.add_argument('--topology', action='store_true')
    ap.add_argument('--group_csv', default=None, help='csv with columns case,group (e.g. M&Ms vendor)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--opts', nargs='*', default=[])
    args = ap.parse_args()

    cfg = load_cfg(args.cfg, args.opts)
    C = cfg['n_cls']
    model = build_model(cfg).cuda()
    model.load_state_dict(torch.load(args.ckpt, map_location='cuda')[args.weights])
    model.eval()

    groups = {}
    if args.group_csv:
        with open(args.group_csv) as f:
            groups = {r['case']: r['group'] for r in csv.DictReader(f)}

    rows = []
    for name, path in case_files(cfg, read_ids(split_path(cfg, args.split))):
        img, lab, sp = read_case(path)
        pred = predict_case(model, img, cfg)
        m = case_metrics(pred, lab, C, sp or cfg.get('spacing'))
        row = {'case': name, 'group': groups.get(name.rsplit('_', 1)[0], groups.get(name, ''))}
        for k in ('dsc', 'jc', 'hd95', 'asd'):
            for c in range(1, C):
                row[f'{k}_{cfg["classes"][c]}'] = m[c][k]
            row[k] = np.nanmean([m[c][k] for c in range(1, C)])
        if args.topology:
            row.update(topology_2d_stack(pred, lab, C) if cfg['dims'] == 2 else topology_3d(pred, lab, C))
        rows.append(row)
        print(f"{name}: DSC {row['dsc']:.4f} 95HD {row['hd95']:.2f}")

    out = args.out or os.path.join(os.path.dirname(args.ckpt), f'{args.split}_metrics.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def summary(rs, tag):
        s = ' '.join(f'{k} {np.nanmean([r[k] for r in rs]):.4f}' for k in ('dsc', 'jc', 'hd95', 'asd'))
        print(f'[{tag}] n={len(rs)} {s}')

    summary(rows, 'all')
    for g in sorted({r['group'] for r in rows} - {''}):
        summary([r for r in rows if r['group'] == g], g)
    if args.topology and cfg['dims'] == 2:
        tot = lambda k: sum(r[k] for r in rows)
        print(f"Betti-0 {np.nanmean([r['betti0'] for r in rows]):.3f} "
              f"ring break {100 * tot('ring_breaks') / max(tot('rings'), 1):.1f}% "
              f"adj violation {100 * tot('adj_violation_slices') / max(tot('slices'), 1):.1f}%")
    elif args.topology:
        print(f"Betti-0 {np.mean([r['betti0'] for r in rows]):.3f} "
              f"adj violations/volume {np.mean([r['adj_violations'] for r in rows]):.2f}")


if __name__ == '__main__':
    main()
