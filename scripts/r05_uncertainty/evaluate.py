"""Round-5 step 3: one-shot evaluation of the rules frozen by select_margins.py on the official test period
(2020-07..2022-12) and the independent 2023-01..2026-11 period; models MASTER ('base') and Base-1 ('ic'),
csi300 (n_max 3) / csi800 (n_max 5), 10 seeds. No parameter is chosen here.

Per run: forecast metrics of each score (IC, RankIC, TOP30), stock-level interaction diagnostics, day-level
Spearman of each confidence with the day's RankIC, and the vectorised backtest of every frozen strategy
(daily net active returns kept for the block bootstrap).
Usage: python scripts/r05_uncertainty/evaluate.py results/r05_uncertainty/select_margins.json results/r05_uncertainty/evaluation.pkl
"""
from pathlib import Path
import json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import forecasts as L
import simulator as S

SEL = json.load(open(sys.argv[1]))['selected']
OUT = sys.argv[2]
WIN = {'eval': ('2020-07-01', '2022-12-31'), 'oos': ('2023-01-01', '2026-11-30')}
NMAX = {'csi300': 3, 'csi800': 5}
CONFS = ['impIC', 'sdmu', 'mkthv', 'consensus']


def score_defs():
    """score name -> (uncertainty variable or None, gamma)."""
    g2 = SEL['_passB_gamma']
    sd = {'mu': (None, 0)}
    for u in ['sig', 'hvsig', 'hv20', 'sig_shuf']:
        sd[f'F|{u}'] = (u, SEL[f'F_{u}']['gamma'])
    sd['F|sig@B'] = ('sig', g2['sig'])            # gamma used when the gate was selected (pass B)
    sd['F|hv20@B'] = ('hv20', g2['hv20'])
    sd['F|sig@1'] = ('sig', 1.0)                   # theory (Grinold alpha = IC * sigma * score), fixed in advance
    sd['F|hv20@1'] = ('hv20', 1.0)
    return sd


def strategies():
    """name -> (score, tau, gate conf or None, gate q, n_max override)."""
    t2 = SEL['E2z_tau']
    st = {'E0': ('mu', 0.0, None, None, 30), 'E1': ('mu', 0.0, None, None, None), 'E2z': ('mu', t2, None, None, None)}
    for u in ['sig', 'hvsig', 'hv20', 'sig_shuf']:
        st[f'F_{u}'] = (f'F|{u}', SEL[f'F_{u}']['tau'], None, None, None)
        st[f'E0+F_{u}'] = (f'F|{u}', 0.0, None, None, 30)
    for u in ['sig', 'hv20']:
        st[f'F_{u}@1'] = (f'F|{u}@1', t2, None, None, None)
        st[f'E0+F_{u}@1'] = (f'F|{u}@1', 0.0, None, None, 30)
    for c in CONFS + ['impIC_tshuf']:
        v = SEL[f'mu+G_{c}']
        st[f'G_{c}'] = ('mu', v['tau'], c, v['q'], None)
    for n in ['F|sig', 'F|hv20']:
        for c in CONFS + ['impIC_tshuf']:
            v = SEL[f'{n}+G_{c}']
            st[f"{n.replace('|', '_')}+G_{c}"] = (f'{n}@B', v['tau'], c, v['q'], None)
    return st


def fmetrics(d, score):
    ic, ric, t30 = [], [], []
    for s, e in d['G']:
        sc, y, yr = score[s:e], d['y'][s:e], d['yraw'][s:e]
        ok = np.isfinite(sc) & np.isfinite(y)
        ic.append(np.corrcoef(sc[ok], y[ok])[0, 1])
        ric.append(spearmanr(sc[ok], y[ok])[0])
        top = np.argsort(-sc[ok])[:30]
        t30.append(yr[ok][top].mean() - yr[ok].mean())
    return {'IC': float(np.mean(ic)), 'RankIC': float(np.mean(ric)), 'TOP30': float(np.mean(t30))}


def interaction(d, u):
    r = L.rankday(u, d['G']) - 0.5
    co = []
    for s, e in d['G']:
        y, z, rr = d['y'][s:e], d['zmu'][s:e], r[s:e]
        ok = np.isfinite(y) & np.isfinite(z) & np.isfinite(rr)
        X = np.column_stack([np.ones(ok.sum()), z[ok], z[ok] * rr[ok], rr[ok]])
        co.append(np.linalg.lstsq(X, y[ok], rcond=None)[0])
    co = np.array(co)
    return {'b_mu': float(co[:, 1].mean()), 'b_int': float(co[:, 2].mean()),
            't_int': float(co[:, 2].mean() / (co[:, 2].std(ddof=1) / np.sqrt(len(co))))}


def job(arg):
    tag, uni, sset, seed = arg
    lo, hi = WIN[sset]
    d = L.load_run(tag, uni, 'full', seed, sset)
    G = d['G']
    U = {'sig': d['sig'], 'hvsig': d['hvsig'], 'hv20': d['hv20'], 'sig_shuf': S.shuffle_day(d['sig'], G, 0)}
    raw = {n: (d['zmu'] if u is None else S.alpha(d['zmu'], U[u], g, G)) for n, (u, g) in score_defs().items()}
    res = {'forecast': {k: fmetrics(d, v) for k, v in raw.items()},
           'interaction': {u: interaction(d, U[u]) for u in ['sig', 'hv20', 'hvsig']}}
    C = {c: S.day_conf(d, c, G) for c in CONFS}
    ric = np.array([spearmanr(d['zmu'][s:e][np.isfinite(d['y'][s:e])], d['y'][s:e][np.isfinite(d['y'][s:e])])[0] for s, e in G])
    res['daycorr'] = {c: float(spearmanr(v, ric)[0]) for c, v in C.items()}
    rng = np.random.RandomState(0)
    perms = [rng.permutation(len(C['impIC'])) for _ in range(5)]
    R = {c: S.trailing_rank(v) for c, v in C.items()}
    Rsh = [S.trailing_rank(C['impIC'][p]) for p in perms]
    P = S.Panel(d['inst'], d['dt'], S.prices_for(uni, d['inst'], lo, hi), **{k: L.zday(v, G) for k, v in raw.items()})
    nmax = NMAX[uni]
    res['bt'], res['daily'] = {}, {}
    for name, (sc, tau, c, q, nm_over) in strategies().items():
        nm0 = nm_over or nmax
        if c is None:
            ms = [S.simulate(P, P[sc], nmax=nm0, tau=tau, start=lo, end=hi, daily=True)]
        elif c == 'impIC_tshuf':
            ms = [S.simulate(P, P[sc], nmax=(S.timing_rule(r, q, 0.0) * nm0).astype(int), tau=tau, start=lo, end=hi,
                             daily=True) for r in Rsh]
        else:
            ms = [S.simulate(P, P[sc], nmax=(S.timing_rule(R[c], q, 0.0) * nm0).astype(int), tau=tau, start=lo,
                             end=hi, daily=True)]
        res['bt'][name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0] if k != 'daily'}
        dl = ms[0]['daily']
        res['daily'][name] = ((sum(m['daily']['act'] - m['daily']['cost'] for m in ms) / len(ms)).values.astype(np.float32),
                              dl.index.values)
    return arg, res


if __name__ == '__main__':
    tasks = [(t, u, s, sd) for t in ['ic', 'base'] for u in ['csi300', 'csi800'] for s in ['eval', 'oos'] for sd in range(10)]
    print(len(tasks), 'runs', len(strategies()), 'strategies', flush=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 20))) as ex:
        out = {}
        for arg, res in ex.map(job, tasks):
            out[arg] = res
            print('done', arg, 'F_sig %.3f E2z %.3f' % (res['bt']['F_sig']['cost_IR'], res['bt']['E2z']['cost_IR']), flush=True)
    pickle.dump({'selected': SEL, 'strategies': strategies(), 'runs': out}, open(OUT, 'wb'))
