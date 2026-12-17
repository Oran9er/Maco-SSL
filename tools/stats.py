"""Paired two-sided Wilcoxon test on per-case DSC, each case averaged over seeds.

python tools/stats.py --a runs/acdc/maco_10/seed*/test_metrics.csv --b runs/acdc/abd_10/seed*/test_metrics.csv
"""
import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon


def per_case(files, key):
    acc = {}
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                acc.setdefault(r['case'], []).append(float(r[key]))
    return {k: np.mean(v) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs='+', required=True)
    ap.add_argument('--b', nargs='+', required=True)
    ap.add_argument('--key', default='dsc')
    args = ap.parse_args()
    a, b = per_case(args.a, args.key), per_case(args.b, args.key)
    cases = sorted(set(a) & set(b))
    x, y = np.array([a[c] for c in cases]), np.array([b[c] for c in cases])
    p = wilcoxon(x, y, alternative='two-sided').pvalue
    print(f'n={len(cases)} A {100 * x.mean():.2f} B {100 * y.mean():.2f} diff {100 * (x - y).mean():.2f} p={p:.4f}')


if __name__ == '__main__':
    main()
