"""Round-5 step 1: choose every parameter on the validation years only (csi300 Base-1, fold3 = 2018 /
fold4 = 2019, seeds 0-2; vectorised backtest, top-30, n_max = 3 as the round-4 E1 rule).

Routes from the decoupled uncertainty to returns (all rules evaluated on the same frozen mu):
 F  forecast   alpha = z(mu) * (u / median_day u) ** gamma   u in {sig (two-stage), hvsig (HV20 head), hv20,
               sig shuffled within day};  gamma* by validation IC (forecast criterion) and by cost-IR (portfolio)
 W  sizing     w ~ u ** -p inside the held top-30                u in {sig, hvsig}
 T  timing     exposure a_t = a_lo on days whose day-level confidence is in the bottom tau of its trailing
               120-day history, else 1 (rest in the benchmark)  c in {impIC, sdmu, invsig, mkthv, consensus,
               impIC shuffled over days}
 G  gating     no swaps (n_max = 0) on those low-confidence days
Usage: python scripts/r05_uncertainty/select_rules.py results/r05_uncertainty/select_rules.json
"""
from pathlib import Path
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import forecasts as L
import simulator as S

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/r05_uncertainty/select_rules.json'
WIN = {'fold3': ('2018-01-01', '2018-12-31'), 'fold4': ('2019-01-01', '2019-12-31')}
GAMMAS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
PS = [0.5, 1.0, 2.0]
TAUS = [0.1, 0.2, 0.3, 0.5]
ALOS = [0.0, 0.5]
CONFS = ['impIC', 'sdmu', 'invsig', 'mkthv', 'consensus']
NMAX = 3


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


def unc_vars(d):
    return {'sig': d['sig'], 'hvsig': d['hvsig'], 'hv20': d['hv20'], 'sig_shuf': S.shuffle_day(d['sig'], d['G'], 0)}


def job(arg):
    fold, seed = arg
    lo, hi = WIN[fold]
    d = L.load_run('ic', 'csi300', fold, seed, 'eval')
    G = d['G']
    U = unc_vars(d)
    res = {'F': {}, 'P': {}}
    arrays = {'mu': d['mu']}
    for u, v in U.items():
        for g in GAMMAS:
            a = S.alpha(d['zmu'], v, g, G)
            res['F'][f'{u}|{g}'] = fmetrics(d, a)
            arrays[f'a_{u}_{g}'] = a
    for u in ['sig', 'hvsig']:
        arrays[f'u_{u}'] = U[u]
    pr = S.prices_for('csi300', d['inst'], lo, hi)
    P = S.Panel(d['inst'], d['dt'], pr, **arrays)
    run = lambda **kw: {k: v for k, v in S.simulate(P, start=lo, end=hi, **kw).items()}
    res['P']['base|eq'] = run(score=P['mu'], nmax=NMAX)
    res['P']['base_free|eq'] = run(score=P['mu'], nmax=30)
    for u in U:
        for g in GAMMAS[1:]:
            res['P'][f'F|{u}|{g}'] = run(score=P[f'a_{u}_{g}'], nmax=NMAX)
    for u in ['sig', 'hvsig']:
        for p_ in PS:
            res['P'][f'W|{u}|{p_}'] = run(score=P['mu'], nmax=NMAX, wraw=P[f'u_{u}'] ** -p_)
    C = {c: S.day_conf(d, c, G) for c in CONFS}
    rng = np.random.RandomState(0)
    for k in range(5):
        C[f'impIC_tshuf{k}'] = C['impIC'][rng.permutation(len(C['impIC']))]
    R = {c: S.trailing_rank(v) for c, v in C.items()}
    for c, r in R.items():
        for tau in TAUS:
            for alo in ALOS:
                res['P'][f'T|{c}|{tau}|{alo}'] = run(score=P['mu'], nmax=NMAX, expo=S.timing_rule(r, tau, alo))
            res['P'][f'G|{c}|{tau}'] = run(score=P['mu'], nmax=(S.timing_rule(r, tau, 0.0) * NMAX).astype(int))
    return fold, seed, res


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tasks = [(f, s) for f in WIN for s in [0, 1, 2]]
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(job, tasks))
    agg = {'F': {}, 'P': {}}
    for part in ['F', 'P']:
        keys = out[0][2][part].keys()
        for k in keys:
            ms = [o[2][part][k] for o in out]
            agg[part][k] = {m: float(np.mean([x[m] for x in ms])) for m in ms[0] if not isinstance(ms[0][m], (dict,))}
            agg[part][k]['runs'] = [x.get('cost_IR', x.get('IC')) for x in ms]
    # shuffled-time controls: average over the 5 permutations
    for k in list(agg['P']):
        if 'tshuf0' in k:
            ks = [k.replace('tshuf0', f'tshuf{i}') for i in range(5)]
            agg['P'][k.replace('tshuf0', 'tshuf')] = {m: float(np.mean([agg['P'][kk][m] for kk in ks]))
                                                      for m in agg['P'][k] if m != 'runs'}
    sel = {}
    for u in ['sig', 'hvsig', 'hv20', 'sig_shuf']:
        sel[f'F_ic_{u}'] = max(GAMMAS, key=lambda g: agg['F'][f'{u}|{g}']['IC'])
        sel[f'F_ir_{u}'] = max(GAMMAS[1:], key=lambda g: agg['P'][f'F|{u}|{g}']['cost_IR'])
    sel['W_sig'] = max(PS, key=lambda p_: agg['P'][f'W|sig|{p_}']['cost_IR'])
    for c in CONFS:
        sel[f'T_{c}'] = max(itertools.product(TAUS, ALOS), key=lambda t: agg['P'][f'T|{c}|{t[0]}|{t[1]}']['cost_IR'])
        sel[f'G_{c}'] = max(TAUS, key=lambda t: agg['P'][f'G|{c}|{t}']['cost_IR'])
    json.dump({'agg': agg, 'selected': sel, 'runs': [(o[0], o[1]) for o in out]}, open(OUT, 'w'), indent=1)
    A = agg
    print('== F: forecast (validation mean over 6 runs) ==')
    for u in ['sig', 'hvsig', 'hv20', 'sig_shuf']:
        print(u, ' '.join(f"g={g}: IC {A['F'][f'{u}|{g}']['IC']:.4f} RIC {A['F'][f'{u}|{g}']['RankIC']:.4f} T30 {A['F'][f'{u}|{g}']['TOP30']*100:.3f}" for g in GAMMAS))
    b = A['P']['base|eq']
    print(f"\n== P (n_max=3) base costIR {b['cost_IR']:.3f} nocostIR {b['nocost_IR']:.3f} vol {b['cost_vol']:.3f}; free(30) costIR {A['P']['base_free|eq']['cost_IR']:.3f}")
    for k, v in A['P'].items():
        if k.startswith(('F|', 'W|')) or (k.startswith(('T|', 'G|')) and 'tshuf' not in k) or k.endswith(('tshuf|0.1|0.0', 'tshuf|0.3|0.0', 'tshuf|0.2|0.5', 'tshuf|0.3')):
            print(f"{k:28s} costIR {v['cost_IR']:.3f} ({v['cost_IR']-b['cost_IR']:+.3f}) nocostIR {v['nocost_IR']:.3f} AR {v['cost_AR']:.3f} vol {v['cost_vol']:.3f} turn {v['turnover']:.3f} expo {v['mean_expo']:.2f}")
    print('\nselected', sel)
