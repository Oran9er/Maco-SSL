import argparse
import copy
import json
import logging
import os
import random

import h5py
import numpy as np
import torch
import yaml

from maco.apl import AdaptivePrototypeLearning, ProjectionHead, flatten_pixels, sample_pixels
from maco.data import acdc_slice_files, build_loaders, case_files, read_ids, split_path, strong_aug
from maco.gpm import GraphPathModeling
from maco.inference import predict_case
from maco.losses import entropy, masked_mse, one_hot, sharpen, sup_loss
from maco.priors import data_driven_prior, load_prior
from maco.strategy import (DynamicTrigger, PairWeight, consistency_weight, ema_update, entropy_threshold,
                           learning_rate)
from maco.networks import build_model


def load_cfg(path, opts):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for o in opts:
        k, v = o.split('=', 1)
        d = cfg
        *ks, last = k.split('.')
        for kk in ks:
            d = d[kk]
        d[last] = yaml.safe_load(v)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prior(cfg, ratio):
    variant = cfg['maco']['prior_variant']
    if variant != 'data':
        return load_prior(cfg['prior'], variant)
    ids = read_ids(split_path(cfg, f'labeled_{ratio}'))
    if cfg['dims'] == 2:
        files = acdc_slice_files(cfg['data']['root'], ids)
    else:
        files = [p for _, p in case_files(cfg, ids)]
    labels = (h5py.File(f, 'r')['label'][:] for f in files)
    return torch.tensor(data_driven_prior(labels, cfg['n_cls']), dtype=torch.float32)


def read_case(path):
    with h5py.File(path, 'r') as h:
        sp = tuple(h['spacing'][:]) if 'spacing' in h else None
        return h['image'][:].astype(np.float32), h['label'][:].astype(np.uint8), sp


def validate(model, cfg, ids):
    model.eval()
    dsc = []
    for _, path in case_files(cfg, ids):
        img, lab, _ = read_case(path)
        pred = predict_case(model, img, cfg)
        dsc.append(np.mean([2 * ((pred == c) & (lab == c)).sum() / max((pred == c).sum() + (lab == c).sum(), 1)
                            for c in range(1, cfg['n_cls'])]))
    model.train()
    return float(np.mean(dsc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ratio', required=True)
    ap.add_argument('--seed', type=int, default=2021)
    ap.add_argument('--exp', default='maco')
    ap.add_argument('--opts', nargs='*', default=[])
    args = ap.parse_args()

    cfg = load_cfg(args.cfg, args.opts)
    mc = cfg['maco']
    out = os.path.join('runs', cfg['dataset'], f'{args.exp}_{args.ratio}', f'seed{args.seed}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.yaml'), 'w') as f:
        yaml.safe_dump(dict(cfg, ratio=args.ratio, seed=args.seed), f)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(os.path.join(out, 'log.txt')), logging.StreamHandler()])
    set_seed(args.seed)

    C, dims = cfg['n_cls'], cfg['dims']
    model = build_model(cfg).cuda()
    teacher = copy.deepcopy(model)
    head = ProjectionHead(model.feat_dim, mc['proj_dim']).cuda()
    head_t = copy.deepcopy(head)
    for p in list(teacher.parameters()) + list(head_t.parameters()):
        p.requires_grad_(False)
    teacher.eval()
    head_t.eval()

    prior = build_prior(cfg, args.ratio)
    logging.info('prior (%s):\n%s', mc['prior_variant'], prior.numpy().round(3))
    gpm = GraphPathModeling(model.feat_dim, prior, mc['gat_hidden'], mc['gat_heads'], mc['gat_slope'],
                            mc['margin']).cuda()
    apl = AdaptivePrototypeLearning(C, mc['proj_dim'], mc['m'], mc['beta'], mc['tau_c'],
                                    mc['adaptive_update'], mc['adaptive_weight']).cuda()
    params = list(model.parameters()) + list(head.parameters()) + list(gpm.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])

    lab_iter, unl_iter = build_loaders(cfg, args.ratio)
    trigger = DynamicTrigger(mc['trigger'], mc['trigger_thresh'], mc['trigger_ramp'])
    pair_w = PairWeight(C, mc['conf_window'], mc['pair_weight'])
    val_ids = read_ids(split_path(cfg, 'val')) if os.path.exists(split_path(cfg, 'val')) else None
    best, trace = -1.0, open(os.path.join(out, 'trace.jsonl'), 'a')

    model.train()
    head.train()
    for it in range(cfg['max_iter']):
        for g in opt.param_groups:
            g['lr'] = learning_rate(it, cfg)
        xl, yl = (t.cuda(non_blocking=True) for t in next(lab_iter))
        xu = next(unl_iter)[0].cuda(non_blocking=True)
        nl = xl.shape[0]
        xu_s = strong_aug(xu, dims)

        with torch.no_grad():
            t_out = teacher(torch.cat([xl, xu]), aux=False)
            q = t_out['logits'].softmax(1)
            q_l, q_u = q[:nl], q[nl:]
            mask = entropy(q_u) <= entropy_threshold(it, cfg)
            pseudo = q_u.argmax(1)
            pair_w.update(q_l.argmax(1), yl)

        s_out = model(torch.cat([xl, xu_s]))
        logits, aux_logits = s_out['logits'], s_out['aux_logits']
        l_sup = 0.5 * (sup_loss(logits[:nl], yl, cfg['lam_dice']) + sup_loss(aux_logits[:nl], yl, cfg['lam_dice']))
        mf = mask.float()
        l_con = (masked_mse(sharpen(logits[nl:].softmax(1), cfg['sharpen_T']), q_u, mf) +
                 masked_mse(sharpen(aux_logits[nl:].softmax(1), cfg['sharpen_T']), q_u, mf))
        loss = l_sup + consistency_weight(it, cfg) * l_con

        mask_rate = mf.mean().item()
        gamma = trigger(it, mask_rate)
        l_path = l_proto = torch.zeros((), device='cuda')
        A = None
        if gamma > 0:
            if mc['gpm']:
                prob = torch.cat([one_hot(yl, C), q_u])
                l_path, A = gpm(s_out['feat'], prob, pair_w(pseudo, mask))
            if mc['apl']:
                y_all = torch.cat([yl, torch.where(mask, pseudo, torch.full_like(pseudo, -1))]).flatten()
                idx = sample_pixels(y_all, C, mc['pixels_per_class'])
                with torch.no_grad():
                    z_t = head_t(flatten_pixels(t_out['feat'])[idx])
                apl.update(z_t, y_all[idx])
                l_proto = apl(head(flatten_pixels(s_out['feat'])[idx]), y_all[idx])
            loss = loss + gamma * (mc['lam_path'] * l_path + mc['lam_proto'] * l_proto)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(teacher, model, cfg['ema'])
        ema_update(head_t, head, cfg['ema'])

        if it % 50 == 0:
            logging.info('it %d loss %.4f sup %.4f con %.4f path %.4f proto %.4f mask %.3f gamma %.2f', it,
                         loss.item(), l_sup.item(), l_con.item(), l_path.item(), l_proto.item(), mask_rate, gamma)
        if (it + 1) % cfg['val_every'] == 0 or it + 1 == cfg['max_iter']:
            rec = dict(it=it + 1, mask_rate=mask_rate, gamma=gamma, var=apl.var.tolist(), eta=apl.eta.tolist(),
                       A_gat=None if A is None else A.tolist())
            state = dict(model=model.state_dict(), teacher=teacher.state_dict(), head=head.state_dict(),
                         gpm=gpm.state_dict(), apl=apl.state_dict(), it=it + 1)
            if val_ids:
                rec['val_dsc'] = validate(model, cfg, val_ids)
                logging.info('it %d val DSC %.4f (best %.4f)', it + 1, rec['val_dsc'], max(best, rec['val_dsc']))
                if rec['val_dsc'] > best:
                    best = rec['val_dsc']
                    torch.save(state, os.path.join(out, 'best.pt'))
            torch.save(state, os.path.join(out, 'last.pt'))
            trace.write(json.dumps(rec) + '\n')
            trace.flush()


if __name__ == '__main__':
    main()
