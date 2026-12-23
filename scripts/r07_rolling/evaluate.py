"""Round 7 evaluation: daily IC / RankIC of the fixed epoch ensemble (cross-sectional z-scores of epochs 6..14
averaged) for static and rolling configurations, paired comparisons by seed, 20-day block bootstrap.

Score sources (config name -> where its predictions come from):
  master_static / b1_static : round-4 'full' runs (base / ic); 2020-22 from results_r4, 2023+ from the corrected
                              re-run (results/r07_rolling/reference_predictions, correct return matrix + complete industry snapshots)
  sg_static / dec_static    : results/r07_rolling static runs ('dec_static_master' = MASTER head of the dec runs)
  <tag>_roll                : results/r07_rolling rolling runs, one per year window (key y<Y>); master_roll = MASTER head
                              of the dec rolling runs
Usage: python scripts/r07_rolling/evaluate.py --universe csi300 --seeds 0,1,2 --lo 2023-01-01 --hi 2024-12-31 \
         --configs master_static,b1_static,... --pairs b1_roll-master_roll,... --out results/r07_rolling/screen_csi300.json
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

R7 = 'results/r07_rolling'
REF = os.path.join(R7, 'reference_predictions')
R4 = '/home/liyanjia/MASTER-worktrees/expT-mapr/results_r4'

p = argparse.ArgumentParser()
p.add_argument('--universe', default='csi300')
p.add_argument('--seeds', default='0,1,2')
p.add_argument('--lo', default='2023-01-01')
p.add_argument('--hi', default='2024-12-31')
p.add_argument('--configs', required=True)
p.add_argument('--pairs', default='')
p.add_argument('--main', default='', help='pairs in the Holm family')
p.add_argument('--n_boot', type=int, default=5000)
p.add_argument('--out', default='')
a = p.parse_args()
U = a.universe
LO, HI = pd.Timestamp(a.lo), pd.Timestamp(a.hi)
seeds = [int(s) for s in a.seeds.split(',')]
_IX = {}


def index(path):
    if path not in _IX:
        z = np.load(path)
        dt = z['datetime']
        _, st = np.unique(dt, return_index=True)
        _IX[path] = (dt, z['label_z'], list(zip(st, list(st[1:]) + [len(dt)])))
    return _IX[path]


def daily(P, ixpath):
    """P [E, n] predictions -> DataFrame(date, IC, RIC) of the z-scored epoch ensemble within [LO, HI]."""
    dt, y, G = index(ixpath)
    assert P.shape[1] == len(dt), (P.shape, len(dt), ixpath)
    rows = []
    for s, e in G:
        d = pd.Timestamp(dt[s])
        if d < LO or d > HI:
            continue
        X = P[:, s:e].astype(np.float64)
        Z = ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)).mean(0)
        ok = ~np.isnan(y[s:e])
        if ok.sum() < 10:
            continue
        sc, lab = Z[ok], y[s:e][ok]
        ic = np.corrcoef(sc, lab)[0, 1]
        ric = np.corrcoef(rankdata(sc), rankdata(lab))[0, 1]
        rows.append((d, ic, ric))
    return pd.DataFrame(rows, columns=['date', 'IC', 'RIC']).set_index('date')


def static_ref(tag, seed):
    parts = []
    # 2020-07 .. 2022-12 (official test file incl. 8 padding days: dates filtered by LO/HI and >= 2020-07-01)
    if LO <= pd.Timestamp('2022-12-31'):
        P = np.load(f'{R4}/{tag}_{U}_full_{seed}_preds.npz')['test'][6:15]
        df = daily(P, f'{R4}/index_{U}_test.npz')
        parts.append(df[df.index >= pd.Timestamp('2020-07-01')])
    if HI >= pd.Timestamp('2023-01-01'):
        P = np.load(f'{REF}/{tag}_{U}_full_{seed}_preds.npz')['oos'][6:15]
        parts.append(daily(P, f'{REF}/index_{U}_oos.npz'))
    return pd.concat(parts)


def static_r7(tag, seed, master=False):
    f = np.load(f'{R7}/{tag}_{U}_static_{seed}_preds.npz')
    parts = []
    for s in ('test', 'oos'):
        k = s + ('_master' if master else '')
        if k in f.files:
            parts.append(daily(f[k], f'{R7}/index_{U}_{s}.npz'))
    return pd.concat(parts)


def roll(tag, seed, master=False):
    parts = []
    for Y in range(LO.year, HI.year + 1):
        fn = f'{R7}/{tag}_{U}_y{Y}_{seed}_preds.npz'
        if not os.path.exists(fn):
            raise FileNotFoundError(fn)
        k = f'y{Y}' + ('_master' if master else '')
        parts.append(daily(np.load(fn)[k], f'{R7}/index_{U}_y{Y}.npz'))
    return pd.concat(parts)


def series(cfg, seed):
    if cfg == 'master_static':
        return static_ref('base', seed)
    if cfg == 'b1_static':
        return static_ref('ic', seed)
    if cfg == 'dec_static_master':
        return static_r7('dec', seed, master=True)
    if cfg.endswith('_static'):
        return static_r7(cfg[:-7], seed)
    if cfg == 'master_roll':
        return roll('dec', seed, master=True)
    if cfg.endswith('_roll'):
        return roll(cfg[:-5], seed)
    raise ValueError(cfg)


def block_boot(diff, L, n, rng):
    diff = diff[~np.isnan(diff)]
    T = len(diff)
    nb = int(np.ceil(T / L))
    st = rng.randint(0, T - L + 1, (n, nb))
    idx = (st[:, :, None] + np.arange(L)[None, None, :]).reshape(n, -1)[:, :T]
    means = diff[idx].mean(1)
    return {'ci95': [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            'p': float(min(1, 2 * min((means <= 0).mean(), (means >= 0).mean())))}


S = {}
res = {'universe': U, 'period': [a.lo, a.hi], 'configs': {}, 'pairs': {}}
for cfg in a.configs.split(','):
    S[cfg] = {}
    for s in seeds:
        try:
            S[cfg][s] = series(cfg, s)
        except FileNotFoundError as e:
            print('missing', cfg, s, e)
    if not S[cfg]:
        continue
    rows = {s: {'IC': df.IC.mean(), 'ICIR': df.IC.mean() / df.IC.std(ddof=0), 'RIC': df.RIC.mean(),
                'RICIR': df.RIC.mean() / df.RIC.std(ddof=0), 'days': len(df),
                **{f'RIC_{y}': df.RIC[df.index.year == y].mean() for y in sorted(set(df.index.year))}}
            for s, df in S[cfg].items()}
    keys = list(next(iter(rows.values())))
    res['configs'][cfg] = {k: {'mean': float(np.mean([r[k] for r in rows.values()])),
                               'std': float(np.std([r[k] for r in rows.values()], ddof=1)) if len(rows) > 1 else 0.0,
                               'seeds': {s: float(r[k]) for s, r in rows.items()}} for k in keys}
    c = res['configs'][cfg]
    print(f"{cfg:20s} n={len(rows)} IC {c['IC']['mean']:.4f} ICIR {c['ICIR']['mean']:.3f} RIC {c['RIC']['mean']:.4f}±{c['RIC']['std']:.4f} "
          f"RICIR {c['RICIR']['mean']:.3f} | " + ' '.join(f"{k[4:]} {c[k]['mean']:.4f}" for k in keys if k.startswith('RIC_')))

for pair in filter(None, a.pairs.split(',')):
    x, b = pair.split('-', 1)
    common = sorted(set(S.get(x, {})) & set(S.get(b, {})))
    if not common:
        continue
    out = {}
    for m in ('RIC', 'IC'):
        dv, per_year, daily_d = [], {}, []
        for s in common:
            j = S[x][s][[m]].join(S[b][s][[m]], lsuffix='_x', rsuffix='_b', how='inner')
            d = j[f'{m}_x'] - j[f'{m}_b']
            dv.append(d.mean())
            daily_d.append(d)
            for y in sorted(set(d.index.year)):
                per_year.setdefault(y, []).append(d[d.index.year == y].mean())
        dv = np.array(dv)
        dd = pd.concat(daily_d, axis=1).mean(1).sort_index().values
        rec = {'diff': float(dv.mean()), 'wins': int((dv > 0).sum()), 'n': len(dv), 'seeds': dv.tolist(),
               'p_t': float(stats.ttest_1samp(dv, 0).pvalue) if len(dv) > 1 else float('nan'),
               'years': {int(y): {'diff': float(np.mean(v)), 'wins': int((np.array(v) > 0).sum())} for y, v in per_year.items()},
               'boot20': block_boot(dd, 20, a.n_boot, np.random.RandomState(0))}
        out[m] = rec
    out['family'] = 'main' if pair in a.main.split(',') else 'extra'
    res['pairs'][pair] = out
main = sorted([(k, v['RIC']['p_t']) for k, v in res['pairs'].items() if v['family'] == 'main'], key=lambda t: t[1])
mx = 0
for i, (k, pv) in enumerate(main):
    mx = max(mx, min(1, (len(main) - i) * pv))
    res['pairs'][k]['RIC']['p_holm'] = float(mx)
for k, v in res['pairs'].items():
    r = v['RIC']
    print(f"{k:34s} dRIC {r['diff']:+.4f} [{r['wins']}/{r['n']}] p_t {r['p_t']:.3f}" +
          (f" holm {r['p_holm']:.3f}" if 'p_holm' in r else '') +
          f" boot20 p {r['boot20']['p']:.3f} CI [{r['boot20']['ci95'][0]:+.4f},{r['boot20']['ci95'][1]:+.4f}] | " +
          ' '.join(f"{y}: {t['diff']:+.4f} [{t['wins']}]" for y, t in r['years'].items()) +
          f" | dIC {v['IC']['diff']:+.4f} [{v['IC']['wins']}]")
if a.out:
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
