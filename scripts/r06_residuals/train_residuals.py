"""Round-6 Phase B: frozen-MASTER residual heads (plan 4, section 4).

For one seed: load the frozen fold-3 MASTER checkpoint (trained on days <= 2017-12-22), dropout off, and cache for
every stock-day of 2018 (calibration) and 2019 (evaluation):
  base   raw MASTER score;  z  temporal-aggregated 256-d representation;  h_last / h_prev  T-Attention output of
  the last day / mean of the previous seven days;  neighbour means of z (self excluded, empty -> 0) over the
  point-in-time CSRC industry graph and the Corr60 top-10 graph (returns strictly before t), and over the same two
  graphs relabelled by a fixed random key per instrument (one permutation per day applied to both graphs).
Heads (each 3 x 256 inputs, same linear ridge):
  real   [z, ind-mean, corr-mean]   stock  [z, h_last, h_prev]   rand  [z, rand-ind-mean, rand-corr-mean]
Target on the calibration year: extreme-trimmed (2.5% each side) and z-scored label minus the base score.
Loss: mean over days of the within-day MSE + 0.01 ||w||^2 (intercept free); features standardised on 2018 only.
Final score = base + head; neutral (w = 0, b = 0) reproduces the frozen MASTER bit for bit (checked).
Usage: python scripts/r06_residuals/train_residuals.py --tag master_official --seed 0
"""
from pathlib import Path
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mars.master import MASTERModel
from mars.base_model import drop_extreme, zscore, daily_ic
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--tag', default='master_official')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--universe', default='csi300')
p.add_argument('--lam', type=float, default=0.01)
p.add_argument('--ckpt_dir', default='/data/models/MARS/MARS_r6')
p.add_argument('--data_dir', default='/data/dataset/MASTER')
p.add_argument('--relation_dir', default='/data/dataset/MASTER/MASTER_relations')
p.add_argument('--out', default='results/r06_residuals')
p.add_argument('--gpu', type=int, default=0)
a = p.parse_args()
t_all = time.time()
ds = pickle.load(open(f'{a.data_dir}/opensource/{a.universe}_dl_train.pkl', 'rb'))
_cal = ds.get_index().get_level_values('datetime').unique().sort_values()
_f19 = int(np.searchsorted(_cal, np.datetime64('2019-01-01')))
# calibration year ends 5 trading days before the first evaluation day (labels use close_{t+5})
EV = {'v2018': ('2018-01-01', str(_cal[_f19 - 6].date())), 'v2019': ('2019-01-01', '2019-12-31')}
rel.attach(ds, a.relation_dir, a.universe, 'train', returns=True)
kw = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
          beta=5 if a.universe == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
          n_epochs=1, lr=1e-5, GPU=a.gpu, seed=a.seed)
m = MASTERModel(relations=[], **kw)
m.load_param(f'{a.ckpt_dir}/{a.tag}_{a.universe}_{a.seed}_e14.pkl')
m.model.eval()
g = MASTERModel(relations=['ind', 'dcorr'], **kw)         # only used to build the point-in-time adjacencies
net = m.model

# fixed random key per instrument (independent of the global RNG)
all_inst = np.unique(np.asarray(ds.get_index().get_level_values('instrument')))
KEY = dict(zip(all_inst, np.random.RandomState(20261201).permutation(len(all_inst))))


def neigh_mean(z, adj):
    adj = adj.float()
    deg = adj.sum(1, keepdim=True)
    return torch.where(deg > 0, adj @ z / deg.clamp(min=1), torch.zeros_like(z))


def extract(lo, hi):
    db = m.batches(ds, (lo, hi))
    F = {k: [] for k in ['base', 'z', 'h_last', 'h_prev', 'n_ind', 'n_corr', 'r_ind', 'r_corr']}
    lab, day = [], []
    eye_cache = {}
    with torch.no_grad():
        for k in range(len(db)):
            data, info = db.get(k)
            x = data[:, :, :-1].to(m.device).float()
            src = x[:, :, :net.gate_input_start_index] * torch.unsqueeze(
                net.feature_gate(x[:, -1, net.gate_input_start_index:net.gate_input_end_index]), dim=1)
            h = net.layers[2](net.layers[1](net.layers[0](src)))
            z = net.layers[4](net.layers[3](h))
            base = net.layers[5](z).squeeze(-1)
            n = len(info['inst'])
            adjs, _ = g.build_adjs(info)
            eye = torch.eye(n, dtype=torch.bool, device=m.device)
            A_ind, A_corr = adjs['ind'] & ~eye, adjs['dcorr'] & ~eye
            perm = torch.from_numpy(np.argsort([KEY[s] for s in info['inst']])).to(m.device)
            R_ind, R_corr = A_ind[perm][:, perm], A_corr[perm][:, perm]
            F['base'].append(base)
            F['z'].append(z)
            F['h_last'].append(h[:, -1])
            F['h_prev'].append(h[:, :-1].mean(1))
            F['n_ind'].append(neigh_mean(z, A_ind))
            F['n_corr'].append(neigh_mean(z, A_corr))
            F['r_ind'].append(neigh_mean(z, R_ind))
            F['r_corr'].append(neigh_mean(z, R_corr))
            lab.append(data[:, -1, -1].numpy())
            day.append(np.full(n, k))
    F = {k: torch.cat(v).double().cpu().numpy() for k, v in F.items()}
    F['label'] = np.concatenate(lab)
    F['day'] = np.concatenate(day)
    F['n_days'] = len(db)
    return F, db


t0 = time.time()
C, dbc = extract(*EV['v2018'])
E, dbe = extract(*EV['v2019'])
t_cache = time.time() - t0

# neutral check: cached base score == evaluate() of the frozen network, bit for bit
_, o = m.evaluate(ds, date_range=EV['v2019'])
neutral_diff = float(np.abs(o['pred'].astype(np.float64) - E['base'].astype(np.float32).astype(np.float64)).max())
print('neutral max|diff| =', neutral_diff, flush=True)

HEADS = {'real': ['z', 'n_ind', 'n_corr'], 'stock': ['z', 'h_last', 'h_prev'], 'rand': ['z', 'r_ind', 'r_corr']}


def calib_target(F):
    """trimmed + z-scored label minus base; mask of the kept samples; per-sample weight 1 / (D * n_d)."""
    y = np.full(len(F['label']), np.nan)
    for d in range(F['n_days']):
        ix = np.where(F['day'] == d)[0]
        lt = torch.from_numpy(F['label'][ix].astype(np.float32))
        keep, l = drop_extreme(lt)
        y[ix[keep.numpy()]] = zscore(l).numpy()
    ok = np.isfinite(y)
    r = y - F['base']
    nd = np.bincount(F['day'][ok], minlength=F['n_days'])
    w = 1.0 / (F['n_days'] * nd[F['day']])
    return r, ok, w


def fit(cols, lam=None):
    lam = a.lam if lam is None else lam
    X = np.concatenate([C[c] for c in cols], 1)
    mu, sd = X.mean(0), X.std(0) + 1e-12            # scaling fitted on the calibration year only
    X = (X - mu) / sd
    r, ok, w = calib_target(C)
    X, r, w = X[ok], r[ok], w[ok]
    xm = (w[:, None] * X).sum(0) / w.sum()
    ym = (w * r).sum() / w.sum()
    Xc, rc = X - xm, r - ym
    A = (Xc * w[:, None]).T @ Xc + lam * np.eye(X.shape[1])
    coef = np.linalg.solve(A, (Xc * w[:, None]).T @ rc)
    b = ym - xm @ coef
    return mu, sd, coef, b


def score(F, model):
    mu, sd, coef, b = model
    X = (np.concatenate([F[c] for c in model_cols[id(model)]], 1) - mu) / sd
    return F['base'] + X @ coef + b


def metrics(F, s):
    ic, ric = [], []
    for d in range(F['n_days']):
        ix = F['day'] == d
        x, y = daily_ic(s[ix].astype(np.float64), F['label'][ix].astype(np.float64))
        ic.append(x)
        ric.append(y)
    ic, ric = np.array(ic), np.array(ric)
    return {'IC': float(np.nanmean(ic)), 'ICIR': float(np.nanmean(ic) / np.nanstd(ic)), 'RIC': float(np.nanmean(ric)),
            'RICIR': float(np.nanmean(ric) / np.nanstd(ric))}, ric


model_cols = {}
res = {'tag': a.tag, 'seed': a.seed, 'neutral_max_abs_diff': neutral_diff, 'lam': a.lam, 'calib': EV['v2018'],
       'n_calib_days': int(C['n_days']), 'n_eval_days': int(E['n_days'])}
daily = {}
mb, daily['base'] = metrics(E, E['base'])
res['base'] = {'v2019': mb, 'v2018': metrics(C, C['base'])[0]}
t0 = time.time()
for name, cols in HEADS.items():
    mdl = fit(cols)
    model_cols[id(mdl)] = cols
    res[name] = {}
    for yr, F in [('v2018', C), ('v2019', E)]:
        s = score(F, mdl)
        mm, ric = metrics(F, s)
        res[name][yr] = mm
        if yr == 'v2019':
            daily[name] = ric
            res[name]['corr_with_base'] = float(np.mean([np.corrcoef(s[F['day'] == d], F['base'][F['day'] == d])[0, 1]
                                                         for d in range(F['n_days'])]))
            res[name]['coef_norm'] = float(np.linalg.norm(mdl[2]))
            hd = s - F['base']
            res[name]['head_sd_over_base_sd'] = float(np.mean([hd[F['day'] == d].std() / F['base'][F['day'] == d].std()
                                                               for d in range(F['n_days'])]))
    # descriptive shrinkage path (NOT used by the gate, which uses --lam): 2019 RankIC for larger ridge penalties
    res[name]['sweep'] = {}
    for lam in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        mdl2 = fit(cols, lam)
        model_cols[id(mdl2)] = cols
        res[name]['sweep'][str(lam)] = {yr: metrics(F, score(F, mdl2))[0]['RIC'] for yr, F in [('v2018', C), ('v2019', E)]}
    print(name, {yr: {k: round(v, 4) for k, v in res[name][yr].items()} for yr in ['v2018', 'v2019']}, flush=True)
res['time'] = {'cache': t_cache, 'fit': time.time() - t0, 'total': time.time() - t_all}
print('base', {k: round(v, 4) for k, v in mb.items()})
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f'{a.out}/resid_{a.tag}_{a.universe}_{a.seed}.json', 'w'), indent=1)
np.savez_compressed(f'{a.out}/resid_{a.tag}_{a.universe}_{a.seed}_daily.npz', **daily)
print('done %.0fs' % (time.time() - t_all))
