"""Round-5 helpers: turn the decoupled (two-stage) uncertainty into return forecasts / portfolio decisions.

Loads, for one run, the per-stock arrays of round 4 (worktree expT-mapr):
  mu        epoch-ensemble mean (epochs 6..14, label-z units)           <- results_r4_stage2/<run>_<set>.npz
  s, nu     two-stage Student-t scale / dof; sig = s*sqrt(nu/(nu-2))    <- same file
  hvsig     HV20-only Student-t predictive std (control)               <- same file
  hv20      20-day historical volatility
  y, yraw   cross-sectionally z-scored label and raw 5-day return     <- results_r4/index_<uni>_<set>.npz
  epo       epistemic (snapshot) dispersion: std over epochs 6..14 of the per-day z-scored predictions
Validation sets (selection): csi300 Base-1 ('ic') fold3 (2018) / fold4 (2019), seeds 0-2.
Evaluation sets (read once): 'test' (2020-07..2022-12) and 'oos' (2023-01..2026-11), 10 seeds.
"""
import os
import numpy as np

R4 = os.environ.get('R4_DIR', '/home/liyanjia/MASTER-worktrees/expT-mapr')
VAL = {'fold3': 'v2018', 'fold4': 'v2019'}
EPOCHS = list(range(6, 15))


def groups(dt):
    _, st = np.unique(dt, return_index=True)
    return list(zip(st, list(st[1:]) + [len(dt)]))


def zday(x, G):
    out = np.full(len(x), np.nan, np.float64)
    for s, e in G:
        v = x[s:e].astype(np.float64)
        ok = np.isfinite(v)
        if ok.sum() > 1:
            out[s:e] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)
    return out


def rankday(x, G):
    """cross-sectional percentile rank in (0, 1) (NaN kept)."""
    from scipy.stats import rankdata
    out = np.full(len(x), np.nan)
    for s, e in G:
        v = x[s:e]
        ok = np.isfinite(v)
        if ok.sum():
            out[s:e][ok] = (rankdata(v[ok]) - 0.5) / ok.sum()
    return out


def load_run(tag, uni, proto, seed, sset):
    """proto: 'fold3' | 'fold4' | 'full';  sset: 'eval' (fold year or test) | 'oos'."""
    s2 = np.load(f'{R4}/results_r4_stage2/{tag}_{uni}_{proto}_{seed}_{sset}.npz')
    pkey = VAL[proto] if proto in VAL else {'eval': 'test', 'oos': 'oos'}[sset]
    ix = np.load(f'{R4}/results_r4/index_{uni}_{pkey}.npz')
    assert (ix['instrument'] == s2['instrument']).all()
    P = np.load(f'{R4}/results_r4/{tag}_{uni}_{proto}_{seed}_preds.npz')[pkey][EPOCHS].astype(np.float64)
    dt = s2['datetime']
    G = groups(dt)
    Z = np.stack([zday(p, G) for p in P])
    nu = s2['nu_repr_studentt'].astype(np.float64)
    nuh = s2['nu_hv_studentt'].astype(np.float64)
    d = dict(inst=s2['instrument'], dt=dt, G=G, mu=s2['mu'].astype(np.float64),
             s=s2['scale_repr_studentt'].astype(np.float64), nu=nu,
             sig=s2['scale_repr_studentt'] * np.sqrt(nu / (nu - 2)),
             hvsig=s2['scale_hv_studentt'] * np.sqrt(nuh / (nuh - 2)),
             hv20=s2['hv20'].astype(np.float64), y=ix['label_z'].astype(np.float64),
             yraw=ix['label_raw'].astype(np.float64), epo=Z.std(0), zmu=zday(s2['mu'], G))
    return d


def ens_z(tag, uni, proto, seed, sset, G):
    """per-day z-score of the epoch-ensemble (epochs 6..14) raw prediction of one run (no stage-2 file needed)."""
    pkey = VAL[proto] if proto in VAL else {'eval': 'test', 'oos': 'oos'}[sset]
    P = np.load(f'{R4}/results_r4/{tag}_{uni}_{proto}_{seed}_preds.npz')[pkey][EPOCHS].astype(np.float64)
    return zday(P.mean(0), G)


def seed_dispersion(tag, uni, proto, seeds, sset, G):
    """std over seeds of the per-day z-scored epoch-ensemble prediction (multi-seed epistemic dispersion) and
    the seed-mean prediction (z units)."""
    Zs = np.stack([ens_z(tag, uni, proto, sd, sset, G) for sd in seeds])
    return Zs.std(0), Zs.mean(0)
