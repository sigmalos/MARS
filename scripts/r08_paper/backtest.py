"""Paper trading, replay part 2: Qlib Exchange backtests of the replay signals (results/r08_paper/replay/signals_<u>.npz).

Account 10,000,000 CNY, TopkDropout top-30, board-aware price limits, buy 0.05% / sell 0.15% / min 5, 100-share lots.
Runs: deployable signal x {n_drop main (3 / 5) close, n_drop 30 close, n_drop main open} for every model; every
seed x {n_drop main, close}. Signal day s -> trade on s+1 (close, or open for the sensitivity run).
Outputs results/r08_paper/replay/backtests/<u>__<model>__<who>__<setting>.pkl (report, indicators, holdings) and results/r08_paper/replay/backtest.json.
"""
import argparse, json, logging, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_lib as L

p = argparse.ArgumentParser()
p.add_argument('--qlib_dir', default='/data/dataset/qlib_cn_chenditc/release_20261202/extracted/qlib_bin')
p.add_argument('--start', default='2023-01-04')
p.add_argument('--end', default='2026-11-11')
p.add_argument('--workers', type=int, default=16)
p.add_argument('--n_boot', type=int, default=5000)
p.add_argument('--dir', default=os.path.join(L.PAPER_OUT, 'replay'))
a = p.parse_args()
OUT = f'{a.dir}/backtests'
os.makedirs(OUT, exist_ok=True)


def holdings(pos):
    rows = []
    for d, ps in pos.items():
        for s, v in ps.position.items():
            if isinstance(v, dict):
                rows.append((d, s, v['amount'], v['price'], v['weight']))
    return pd.DataFrame(rows, columns=['datetime', 'instrument', 'amount_adj', 'price_adj', 'weight'])


def metrics(rep, ind):
    ex_net = rep['return'] - rep['cost'] - rep['bench']
    ex_gross = rep['return'] - rep['bench']
    m = {f'net_{k}': v for k, v in L.risk(ex_net).items()}
    m.update({f'gross_{k}': v for k, v in L.risk(ex_gross).items()})
    nav = rep['account'] / L.ACCOUNT
    bench_nav = (1 + rep['bench']).cumprod()
    yrs = len(rep) / 252
    m.update({'final_account': float(rep['account'].iloc[-1]), 'abs_CAGR': float(nav.iloc[-1] ** (1 / yrs) - 1),
              'bench_CAGR': float(bench_nav.iloc[-1] ** (1 / yrs) - 1),
              'abs_MDD': float((nav / nav.cummax() - 1).min()), 'turnover': float(rep['turnover'].mean()),
              'cost_total': float(rep['total_cost'].iloc[-1]),
              'ffr': float(ind['ffr'].mean()), 'days': int(len(rep))})
    for y in sorted(set(rep.index.year)):
        e = ex_net[rep.index.year == y]
        m[f'net_ex_{y}'] = float(e.sum())   # sum of daily net excess returns in year y (qlib 'sum' convention)
    return m


def job(t):
    u, model, who, setting = t
    fn = f'{OUT}/{u}__{model}__{who}__{setting}.pkl'
    if os.path.exists(fn):
        return t, pickle.load(open(fn, 'rb'))['metrics']
    import qlib
    qlib.init(provider_uri=a.qlib_dir, region='cn', logging_level=logging.ERROR, kernels=1)
    z = np.load(f'{a.dir}/signals_{u}.npz')
    v = z[f'{model}__deploy'] if who == 'deploy' else z[f'{model}__seeds'][L.MODELS[model]['seeds'].index(int(who[1:]))]
    sig = L.to_series(v, z['instrument'], z['datetime'])
    n_drop = 30 if setting == 'nd30_close' else L.N_DROP[u]
    deal = 'open' if setting.endswith('open') else 'close'
    rep, pos, ind = L.run_backtest(sig, u, a.start, a.end, n_drop=n_drop, deal_price=deal)
    m = metrics(rep, ind)
    pickle.dump({'report': rep, 'indicators': ind, 'holdings': holdings(pos), 'metrics': m}, open(fn + '.tmp', 'wb'))
    os.replace(fn + '.tmp', fn)
    return t, m


tasks = []
for u in ('csi300', 'csi800'):
    z = np.load(f'{a.dir}/signals_{u}.npz')
    models = sorted({k.split('__')[0] for k in z.files if '__' in k})
    for mdl in models:
        for st in ('main_close', 'nd30_close', 'main_open'):
            tasks.append((u, mdl, 'deploy', st))
        if mdl != 'OFFICIAL':
            for s in L.MODELS[mdl]['seeds']:
                tasks.append((u, mdl, f's{s}', 'main_close'))
print(len(tasks), 'backtests', flush=True)
R = {}
with ProcessPoolExecutor(a.workers) as ex:
    for t, m in ex.map(job, tasks):
        R['__'.join(t)] = m
        if t[2] == 'deploy':
            print(' '.join(t), 'net ex AR %.3f IR %.2f MDD %.3f | abs CAGR %.3f | turnover %.3f ffr %.3f' % (
                m['net_AR'], m['net_IR'], m['net_MDD'], m['abs_CAGR'], m['turnover'], m['ffr']), flush=True)


def block_boot(diff, n, L_=20, seed=0):
    diff = np.asarray(diff)
    T = len(diff)
    rng = np.random.RandomState(seed)
    st = rng.randint(0, T - L_ + 1, (n, int(np.ceil(T / L_))))
    idx = (st[:, :, None] + np.arange(L_)[None, None, :]).reshape(n, -1)[:, :T]
    mm = diff[idx].mean(1) * 252
    return {'ci95_ann': [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))],
            'p': float(min(1, 2 * min((mm <= 0).mean(), (mm >= 0).mean())))}


def net_ex(u, model, who, setting):
    rep = pickle.load(open(f'{OUT}/{u}__{model}__{who}__{setting}.pkl', 'rb'))['report']
    return rep['return'] - rep['cost'] - rep['bench']


PAIRS = L.PRIMARY + [('R-DEC', 'R-MASTER', 'csi300'), ('R-MASTER', 'S-MASTER', 'csi300'), ('R-MARS', 'S-MARS', 'csi300'),
                     ('S-MASTER', 'OFFICIAL', 'csi300'), ('S-MASTER', 'OFFICIAL', 'csi800')]
summary = {'runs': R, 'pairs': {}}
for x, y, u in PAIRS:
    o = {}
    for st in ('main_close', 'nd30_close', 'main_open'):
        d = net_ex(u, x, 'deploy', st) - net_ex(u, y, 'deploy', st)
        o[st] = {'ann_diff': float(d.mean() * 252), 'ann_diff_2025_26': float(d[d.index.year >= 2025].mean() * 252),
                 'block': block_boot(d.values, a.n_boot)}
    seeds = [s for s in L.MODELS[x]['seeds'] if s in L.MODELS[y]['seeds']] if 'OFFICIAL' not in (x, y) else []
    if seeds:
        dd = np.array([R[f'{u}__{x}__s{s}__main_close']['net_AR'] - R[f'{u}__{y}__s{s}__main_close']['net_AR'] for s in seeds])
        di = np.array([R[f'{u}__{x}__s{s}__main_close']['net_IR'] - R[f'{u}__{y}__s{s}__main_close']['net_IR'] for s in seeds])
        o['seeds'] = {'net_AR_diff': dd.tolist(), 'net_IR_diff': di.tolist(), 'improving_AR': int((dd > 0).sum()), 'n': len(seeds)}
    summary['pairs'][f'{u}/{x}-{y}'] = o
    print(f'{u} {x}-{y}: net excess AR diff {o["main_close"]["ann_diff"]:+.3f} block p {o["main_close"]["block"]["p"]:.3f}'
          + (f' | seeds improving {o["seeds"]["improving_AR"]}/{o["seeds"]["n"]}' if seeds else ''), flush=True)
json.dump(summary, open(f'{a.dir}/backtest.json', 'w'), indent=1)
print('written', f'{a.dir}/backtest.json')
