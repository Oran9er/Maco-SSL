# MaCo: Anatomical Prior-Driven Macroscopic Contrastive Learning for Semi-Supervised Medical Image Segmentation

## Layout
```
maco/networks.py    U-Net (2D) / V-Net (3D), main + auxiliary decoder, base 16 channels
maco/gpm.py         Graph Path Modeling: class prototypes, GAT, W_static, L_path (Eq. 5-7)
maco/apl.py         Adaptive Prototype Learning: memory bank, eta_c / omega_c, L_proto (Eq. 8-12)
maco/strategy.py    dynamic trigger gamma_t, pairwise weight w_cc', EMA, schedules (Eq. 13-15)
maco/losses.py      CE + Dice, sharpening, entropy gate, masked consistency (Eq. 1-4)
maco/priors.py      prior loading, graph variants (uniform/binary/random/noisy), data-driven prior
maco/metrics.py     DSC, Jaccard, 95HD, ASD (mm), Betti-0 error, ring break, adjacency violation
train.py / test.py  training (Eq. 16) and evaluation
tools/              preprocessing, split generation, paired Wilcoxon test
priors/*.json       anatomical prior matrices in label order
splits/<dataset>/   patient-level splits: train, val, test, labeled_<r>, unlabeled_<r>
```

## Data
```
python tools/preprocess.py acdc  --raw <ACDC>/database/training --out data/ACDC
python tools/preprocess.py mmwhs --raw <MM-WHS> --out data/MMWHS
python tools/preprocess.py mnms  --raw <MnM> --csv <MnM info csv> --out data/MnMs
python tools/make_splits.py --mnms_csv <MnM info csv> --mnms_raw <MnM>
```
LA uses the UA-MT h5 files and BraTS19 the SSL4MIS h5 files (FLAIR, whole tumour).

## Train / test
```
python train.py --cfg configs/acdc.yaml --ratio 10 --seed 2021
python test.py  --cfg configs/acdc.yaml --ckpt runs/acdc/maco_10/seed2021/best.pt --topology
python test.py  --cfg configs/mnms.yaml --ckpt runs/acdc/maco_10/seed2021/best.pt --group_csv data/MnMs/vendors.csv
python tools/stats.py --a runs/acdc/maco_10/seed*/test_metrics.csv --b runs/acdc/abd_10/seed*/test_metrics.csv
```
Ratios: ACDC/LA/BraTS19 `10`, `20`; MM-WHS `12.5`, `25`. Seeds 2021, 2022, 2023.
Checkpoints are selected on the validation split when one exists (ACDC, MM-WHS); otherwise the last iteration is used.

## Ablations (`--opts`)
```
maco.gpm=false | maco.apl=false
maco.prior_variant=uniform|binary|random_<seed>|noisy|data
maco.adaptive_update=false maco.adaptive_weight=false   # standard prototype learning
maco.trigger=none|sigmoid
maco.pair_weight=none|pop|conf
maco.lam_path=0.1 maco.lam_proto=0.3
```
