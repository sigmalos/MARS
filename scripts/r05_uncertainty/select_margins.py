"""Round-5 step 2: selection on the validation years with the round-4 score-margin rule (E2) as the baseline.
Step 1 (select_rules.py) showed that inverse-sigma sizing and exposure timing lose on validation; the two surviving
routes are re-selected here on top of the margin rule  swap iff z(score_buy) - z(score_sell) > tau:
 pass A  score in {z(mu)} U {z(alpha_u,gamma)}, u in {sig, hvsig, hv20, sig_shuf}  x  tau      -> (gamma*, tau*) per u
 pass B  score in {mu, alpha_sig(gamma*), alpha_hv20(gamma*)} x day-level gate c x q x tau     -> (q*, tau*) per (score, c)
         gate: no swaps on days whose confidence is below the q-quantile of its trailing 120 days
All choices: argmax of the validation mean cost-IR (6 runs: fold3/fold4 x seeds 0-2, csi300 Base-1, n_max = 3).
"""
from pathlib import Path
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import forecasts as L
import simulator as S

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/r05_uncertainty/select_margins.json'
WIN = {'fold3': ('2018-01-01', '2018-12-31'), 'fold4': ('2019-01-01', '2019-12-31')}
GAMMAS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
QS = [0.3, 0.5, 0.7]
UNC = ['sig', 'hvsig', 'hv20', 'sig_shuf']
CONFS = ['impIC', 'sdmu', 'mkthv', 'consensus'] + [f'impIC_tshuf{k}' for k in range(5)]
NMAX = 3
TASKS = [(f, s) for f in WIN for s in [0, 1, 2]]


def build(fold, seed, scores):
    """scores: list of (name, u, gamma) -> panel of per-day z-scored scores."""
    lo, hi = WIN[fold]
    d = L.load_run('ic', 'csi300', fold, seed, 'eval')
    U = {'sig': d['sig'], 'hvsig': d['hvsig'], 'hv20': d['hv20'], 'sig_shuf': S.shuffle_day(d['sig'], d['G'], 0)}
    arr = {}
    for name, u, g in scores:
        a = d['zmu'] if u is None else S.alpha(d['zmu'], U[u], g, d['G'])
        arr[name] = L.zday(a, d['G'])
    P = S.Panel(d['inst'], d['dt'], S.prices_for('csi300', d['inst'], lo, hi), **arr)
    return d, P, lo, hi


def passA(arg):
    fold, seed = arg
    scores = [('mu', None, 0)] + [(f'F|{u}|{g}', u, g) for u in UNC for g in GAMMAS]
    d, P, lo, hi = build(fold, seed, scores)
    return {f'{n}|{t}': S.simulate(P, P[n], nmax=NMAX, tau=t, start=lo, end=hi) for n, _, _ in scores for t in TAUS}


def passB(arg):
    (fold, seed), scores = arg
    d, P, lo, hi = build(fold, seed, scores)
    C = {c: S.day_conf(d, c, d['G']) for c in CONFS if 'tshuf' not in c}
    rng = np.random.RandomState(0)
    for k in range(5):
        C[f'impIC_tshuf{k}'] = C['impIC'][rng.permutation(len(C['impIC']))]
    R = {c: S.trailing_rank(v) for c, v in C.items()}
    out = {}
    for (n, _, _), c, q, t in itertools.product(scores, CONFS, QS, TAUS):
        nm = (S.timing_rule(R[c], q, 0.0) * NMAX).astype(int)
        out[f'{n}|G|{c}|{q}|{t}'] = S.simulate(P, P[n], nmax=nm, tau=t, start=lo, end=hi)
    return out


def aggregate(outs):
    agg = {}
    for k in outs[0]:
        ms = [o[k] for o in outs]
        agg[k] = {m: float(np.mean([x[m] for x in ms])) for m in ms[0]}
        agg[k]['runs'] = [x['cost_IR'] for x in ms]
    for k in list(agg):            # time-shuffled gate: mean over the 5 permutations
        if 'tshuf0' in k:
            ks = [k.replace('tshuf0', f'tshuf{i}') for i in range(5)]
            agg[k.replace('tshuf0', 'tshuf')] = {m: float(np.mean([agg[kk][m] for kk in ks])) for m in agg[k] if m != 'runs'}
    return agg


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        A = aggregate(list(ex.map(passA, TASKS)))
    sel = {'E2z_tau': max(TAUS, key=lambda t: A[f'mu|{t}']['cost_IR'])}
    for u in UNC:
        g, t = max(itertools.product(GAMMAS, TAUS), key=lambda x: A[f'F|{u}|{x[0]}|{x[1]}']['cost_IR'])
        sel[f'F_{u}'] = {'gamma': g, 'tau': t}
    print('pass A selected', sel, flush=True)
    scoresB = [('mu', None, 0), ('F|sig', 'sig', sel['F_sig']['gamma']), ('F|hv20', 'hv20', sel['F_hv20']['gamma'])]
    with ProcessPoolExecutor(6) as ex:
        B = aggregate(list(ex.map(passB, [(t, scoresB) for t in TASKS])))
    for n, _, _ in scoresB:
        for c in CONFS[:4] + ['impIC_tshuf']:
            q, t = max(itertools.product(QS, TAUS), key=lambda x: B[f'{n}|G|{c}|{x[0]}|{x[1]}']['cost_IR'])
            sel[f'{n}+G_{c}'] = {'q': q, 'tau': t}
    json.dump({'A': A, 'B': B, 'selected': sel}, open(OUT, 'w'), indent=1)
    base = A['mu|0.0']
    print(f"\nE1 (mu, tau 0): costIR {base['cost_IR']:.3f}")
    print('== pass A: cost-IR by tau (rows: score) ==')
    print(' ' * 18 + ''.join(f'{t:>8}' for t in TAUS))
    for n in ['mu'] + [f'F|{u}|{g}' for u in UNC for g in GAMMAS]:
        print(f'{n:18s}' + ''.join(f"{A[f'{n}|{t}']['cost_IR']:8.3f}" for t in TAUS))
    print('\n== pass B: best (q, tau) per score x gate ==')
    for k, v in sel.items():
        if '+G_' in k:
            n, c = k.split('+G_')
            r = B[f"{n}|G|{c}|{v['q']}|{v['tau']}"]
            print(f"{k:24s} q {v['q']} tau {v['tau']}  costIR {r['cost_IR']:.3f} nocostIR {r['nocost_IR']:.3f} turn {r['turnover']:.3f}")
    print('selected', json.dumps(sel))
