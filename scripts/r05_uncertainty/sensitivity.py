"""Round-5 step 6 (descriptive sensitivity, NOT used for selection): is the negative test result an artefact of the
validation-selected extreme parameters (gamma = 4, tau = 3)? Evaluates small fixed grids on test / 2023+:
  scores  z(mu) * (u / median u) ** gamma, u in {sig, hv20, sigperp, sig_shuf}; sigperp = sig / exp(fitted log sig |
          log HV20) per day, i.e. only the part of the two-stage sigma that HV20 does not explain
  rule    n_max cap (E1, tau = 0) and margin tau = 1.5
  gates   on mu, tau = 0: impIC / sdmu / consensus / random days (5 permutations of impIC), q in {0.3, 0.5, 0.7}
Usage: python scripts/r05_uncertainty/sensitivity.py results/r05_uncertainty/selected_rules.json results/r05_uncertainty/sensitivity.pkl
"""
from pathlib import Path
import os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import forecasts as L
import simulator as S
from evaluate import WIN, NMAX, fmetrics, interaction

OUT = sys.argv[2]   # argv[1] = selected_rules.json (read by evaluate on import)
GRID = {'sig': [0.5, 1, 2], 'hv20': [0.5, 1, 2], 'sigperp': [1, 2, 4], 'sig_shuf': [1, 2]}
TAUS = [0.0, 1.5]
QS = [0.3, 0.5, 0.7]


def sigperp(d):
    out = np.full(len(d['sig']), np.nan)
    for s, e in d['G']:
        ls, lh = np.log(d['sig'][s:e]), np.log(d['hv20'][s:e])
        ok = np.isfinite(ls) & np.isfinite(lh)
        c = np.polyfit(lh[ok], ls[ok], 1)
        r = ls - np.polyval(c, np.where(ok, lh, np.nanmedian(lh)))
        out[s:e] = np.exp(r)
    return out


def job(arg):
    tag, uni, sset, seed = arg
    lo, hi = WIN[sset]
    d = L.load_run(tag, uni, 'full', seed, sset)
    G = d['G']
    U = {'sig': d['sig'], 'hv20': d['hv20'], 'sigperp': sigperp(d), 'sig_shuf': S.shuffle_day(d['sig'], G, 0)}
    raw = {'mu': d['zmu']}
    for u, gs in GRID.items():
        for g in gs:
            raw[f'{u}|{g}'] = S.alpha(d['zmu'], U[u], g, G)
    res = {'forecast': {k: fmetrics(d, v) for k, v in raw.items()}, 'interaction': {'sigperp': interaction(d, U['sigperp'])}}
    P = S.Panel(d['inst'], d['dt'], S.prices_for(uni, d['inst'], lo, hi), **{k: L.zday(v, G) for k, v in raw.items()})
    nm = NMAX[uni]
    bt = {}
    for k in raw:
        for t in TAUS:
            bt[f'{k}|tau{t}'] = S.simulate(P, P[k], nmax=nm, tau=t, start=lo, end=hi)
    C = {c: S.day_conf(d, c, G) for c in ['impIC', 'sdmu', 'consensus']}
    rng = np.random.RandomState(0)
    perms = [rng.permutation(len(C['impIC'])) for _ in range(5)]
    R = {c: S.trailing_rank(v) for c, v in C.items()}
    for q in QS:
        for c in R:
            bt[f'G|{c}|{q}'] = S.simulate(P, P['mu'], nmax=(S.timing_rule(R[c], q, 0.0) * nm).astype(int), start=lo, end=hi)
        ms = [S.simulate(P, P['mu'], nmax=(S.timing_rule(S.trailing_rank(C['impIC'][p]), q, 0.0) * nm).astype(int),
                         start=lo, end=hi) for p in perms]
        bt[f'G|random|{q}'] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    res['bt'] = bt
    return arg, res


if __name__ == '__main__':
    tasks = [(t, u, s, sd) for t in ['ic', 'base'] for u in ['csi300', 'csi800'] for s in ['eval', 'oos'] for sd in range(10)]
    out = {}
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 24))) as ex:
        for arg, res in ex.map(job, tasks):
            out[arg] = res
            print('done', arg, flush=True)
    pickle.dump(out, open(OUT, 'wb'))
