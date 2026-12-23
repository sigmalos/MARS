"""Paper trading, replay part 1: signals and prediction metrics of the frozen models, 2023-01-03 .. 2026-11-10.

Sources (all predictions of epochs 6..14):
  S-MASTER / S-MARS : round-4 static runs, corrected 2023+ re-run (results/r07_rolling/reference_predictions, 'oos'[6:15])
  R-*               : rolling runs, y2023 / y2024 results/r07_rolling, y2025 / y2026 results/r08_paper/rolling (DEC: '_master' = MASTER head)
  OFFICIAL          : results/r08_paper/predictions/oos_<u>_OFFICIAL.npz (scripts/r08_paper/predict.py on the 2023+ rebuild)
Per seed: signal = mean of daily z-scores over epochs; deployable = mean of daily z-scores over seeds.
With --threshold_dir, take the first MSE-qualified checkpoint per head and compare with the original replay.
Outputs results/r08_paper/replay/signals_<u>.npz and results/r08_paper/replay/predictions.json (daily IC / RankIC on the raw 5-day label,
per seed and per year, paired comparisons: t-test, Wilcoxon, improving seeds, 20-day block bootstrap, Holm).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_lib as L

p = argparse.ArgumentParser()
p.add_argument('--lo', default='2023-01-03')
p.add_argument('--hi', default='2026-11-10')
p.add_argument('--n_boot', type=int, default=5000)
p.add_argument('--out')
p.add_argument('--threshold_dir', help='results directory of scripts/r07_rolling/train.py runs with --stop_loss')
p.add_argument('--baseline_dir', default=os.path.join(L.PAPER_OUT, 'replay'))
a = p.parse_args()
if a.out is None:
    a.out = os.path.join(a.threshold_dir, 'replay') if a.threshold_dir else os.path.join(L.PAPER_OUT, 'replay')
if a.threshold_dir and os.path.realpath(a.out) == os.path.realpath(a.baseline_dir):
    p.error('threshold results need a separate output directory from the baseline replay')
os.makedirs(a.out, exist_ok=True)
R7, R8 = f'{L.RESULTS}/r07_rolling', f'{L.PAPER_OUT}/rolling'
REF = f'{R7}/reference_predictions'
LO, HI = np.datetime64(a.lo), np.datetime64(a.hi)


def key(inst, dt):
    return np.char.add(np.asarray(dt).astype('datetime64[D]').astype(str), np.asarray(inst).astype(str))


stops = {}


def load_stopped(name, u, seed, split):
    stage = 'static' if split == 'oos' else split
    tag, head = L.RETRAIN[name]
    run = f'{a.threshold_dir}/{tag}_{u}_{stage}_{seed}'
    with open(f'{run}.json') as f:
        meta = json.load(f)
    column = 'train_loss_graph' if tag == 'dec' and head == 'pred' else 'train_loss'
    ep = meta['stop_epochs'][head]
    first_crossing = next((row for row in meta['history'] if row[column] <= meta['stop_loss']), None)
    if first_crossing is None or first_crossing['epoch'] != ep:
        raise ValueError(f'{run}: {head} has no valid first MSE crossing')
    stops.setdefault(f'{u}/{name}', {}).setdefault(seed, {})[stage] = {
        'epochs': ep + 1, 'train_mse': first_crossing[column], 'threshold': meta['stop_loss']}
    with np.load(f'{a.threshold_dir}/index_{u}_{split}.npz') as ix, np.load(f'{run}_preds.npz') as z:
        pred = z[f'{split}_master' if head == 'pred_master' else split]
        if pred.shape != (1, len(ix['datetime'])):
            raise ValueError(f'{run}: expected one stopped prediction for every sample in {split}')
        return key(ix['instrument'], ix['datetime']), pred


def load(name, u, base_key):
    """-> [n_seeds, E, n] predictions aligned with base_key."""
    spec = L.MODELS[name]
    pos = {k: i for i, k in enumerate(base_key)}
    n_epochs = 1 if a.threshold_dir else len(spec.get('epochs', L.EPOCHS))
    P = np.full((len(spec['seeds']), n_epochs, len(base_key)), np.nan, np.float32)
    for i, s in enumerate(spec['seeds']):
        if a.threshold_dir and name != 'OFFICIAL':
            splits = [f'y{y}' for y in range(2023, 2027)] if spec.get('rolling') else ['oos']
            parts = [load_stopped(name, u, s, split) for split in splits]
        elif name in ('S-MASTER', 'S-MARS'):
            tag = 'base' if name == 'S-MASTER' else 'ic'
            ix = np.load(f'{REF}/index_{u}_oos.npz')
            parts = [(key(ix['instrument'], ix['datetime']), np.load(f'{REF}/{tag}_{u}_full_{s}_preds.npz')['oos'][6:15])]
        elif name == 'OFFICIAL':
            z = np.load(f'{L.PAPER_OUT}/predictions/oos_{u}_OFFICIAL.npz')
            parts = [(key(z['instrument'], z['datetime']), z['pred'][i])]
        else:
            tag, sfx = {'R-MASTER': ('dec', '_master'), 'R-MARS': ('b1', ''), 'R-DEC': ('dec', '')}[name]
            parts = []
            for y in range(2023, 2027):
                d = R7 if y <= 2024 else R8
                ix = np.load(f'{d}/index_{u}_y{y}.npz')
                parts.append((key(ix['instrument'], ix['datetime']), np.load(f'{d}/{tag}_{u}_y{y}_{s}_preds.npz')[f'y{y}{sfx}']))
        for k, X in parts:
            sel = np.array([kk in pos for kk in k])
            j = np.array([pos[kk] for kk in k[sel]])
            P[i][:, j] = X[:, sel]
    assert np.isfinite(P).all(), f'{name} {u}: predictions missing for some samples'
    return P


def daily_ic(sig, lab, dt):
    _, st = np.unique(dt, return_index=True)
    rows = []
    for s, e in zip(st, list(st[1:]) + [len(dt)]):
        x, y = sig[s:e], lab[s:e]
        ok = np.isfinite(y)
        rows.append((dt[s], np.corrcoef(x[ok], y[ok])[0, 1], np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]))
    return pd.DataFrame(rows, columns=['date', 'IC', 'RIC']).set_index('date')


def block_boot(diff, n, L_=20, seed=0):
    diff = np.asarray(diff)[~np.isnan(diff)]
    T = len(diff)
    rng = np.random.RandomState(seed)
    st = rng.randint(0, T - L_ + 1, (n, int(np.ceil(T / L_))))
    idx = (st[:, :, None] + np.arange(L_)[None, None, :]).reshape(n, -1)[:, :T]
    m = diff[idx].mean(1)
    return {'ci95': [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            'p': float(min(1, 2 * min((m <= 0).mean(), (m >= 0).mean())))}


def summarize(df):
    out = {'IC': df.IC.mean(), 'ICIR': df.IC.mean() / df.IC.std(ddof=0), 'RIC': df.RIC.mean(),
           'RICIR': df.RIC.mean() / df.RIC.std(ddof=0), 'days': len(df)}
    return {k: float(v) for k, v in out.items()}


def periods(df):
    yrs = {str(y): df[df.index.year == y] for y in sorted(set(df.index.year))}
    yrs['2023-24'] = df[df.index.year <= 2024]
    yrs['2025-26'] = df[df.index.year >= 2025]
    yrs['all'] = df
    return yrs


SECONDARY = [('R-DEC', 'R-MASTER', 'csi300'), ('R-MASTER', 'S-MASTER', 'csi300'), ('R-MARS', 'S-MARS', 'csi300'),
             ('R-MARS', 'S-MASTER', 'csi300'), ('S-MASTER', 'OFFICIAL', 'csi300'), ('S-MASTER', 'OFFICIAL', 'csi800')]
res = {'period': [a.lo, a.hi], 'models': {}, 'pairs': {}}
daily = {}
for u in ('csi300', 'csi800'):
    ix = np.load(f'{REF}/index_{u}_oos.npz')
    m = (ix['datetime'] >= LO) & (ix['datetime'] <= HI)
    inst, dt, lab = ix['instrument'][m], ix['datetime'][m], ix['label_raw'][m]
    base_key = key(inst, dt)
    arrays = {'instrument': inst, 'datetime': dt, 'label_raw': lab}
    for name, spec in L.MODELS.items():
        if u not in spec['universes']:
            continue
        P = load(name, u, base_key)
        S = np.stack([L.seed_signal(P[i], dt) for i in range(len(P))])
        D = L.deploy_signal(S, dt)
        arrays[f'{name}__seeds'] = S.astype(np.float32)
        arrays[f'{name}__deploy'] = D.astype(np.float32)
        r = {'seeds': {}, 'deploy': {}}
        for i, s in enumerate(spec['seeds']):
            df = daily_ic(S[i], lab, dt)
            daily[(u, name, s)] = df
            r['seeds'][s] = {k: summarize(v) for k, v in periods(df).items()}
        df = daily_ic(D, lab, dt)
        daily[(u, name, 'deploy')] = df
        r['deploy'] = {k: summarize(v) for k, v in periods(df).items()}
        r['mean'] = {per: {met: float(np.mean([r['seeds'][s][per][met] for s in spec['seeds']])) for met in ('IC', 'RIC', 'ICIR', 'RICIR')}
                     for per in r['deploy']}
        r['std'] = {per: {met: float(np.std([r['seeds'][s][per][met] for s in spec['seeds']], ddof=1)) if len(spec['seeds']) > 1 else 0.0
                          for met in ('IC', 'RIC')} for per in r['deploy']}
        res['models'][f'{u}/{name}'] = r
        print(u, name, 'RIC all %.4f (deploy %.4f) | 2023-24 %.4f | 2025-26 %.4f' % (
            r['mean']['all']['RIC'], r['deploy']['all']['RIC'], r['mean']['2023-24']['RIC'], r['mean']['2025-26']['RIC']), flush=True)
    np.savez_compressed(f'{a.out}/signals_{u}.npz', **arrays)

protocol_pairs = []
if a.threshold_dir:
    res['stops'] = stops
    res['fixed15_models'] = {}
    fixed_daily = pd.read_pickle(f'{a.baseline_dir}/daily_ic.pkl')
    with open(f'{a.baseline_dir}/predictions.json') as f:
        fixed_replay = json.load(f)
    if fixed_replay['period'] != res['period']:
        raise ValueError('threshold and baseline replays must cover the same dates')
    for u in ('csi300', 'csi800'):
        for name, spec in L.MODELS.items():
            if name == 'OFFICIAL' or u not in spec['universes']:
                continue
            fixed_name = f'{name}-fixed15'
            protocol_pairs.append((name, fixed_name, u))
            res['fixed15_models'][f'{u}/{name}'] = fixed_replay['models'][f'{u}/{name}']
            for s in (*spec['seeds'], 'deploy'):
                fixed = fixed_daily.loc[f'{u}|{name}|{s}'].reindex(daily[u, name, s].index)
                if not np.isfinite(fixed.to_numpy()).all():
                    raise ValueError(f'{u}/{name}/{s}: baseline metrics are missing dates')
                daily[u, fixed_name, s] = fixed
    SECONDARY += [(name, 'OFFICIAL', u) for name, fixed_name, u in protocol_pairs
                  if (name, 'OFFICIAL', u) not in SECONDARY]

for (x, y, u) in L.PRIMARY + SECONDARY + protocol_pairs:
    seeds = [s for s in L.MODELS[x]['seeds'] if s in L.MODELS[y.removesuffix('-fixed15')]['seeds']]
    if a.threshold_dir and y == 'OFFICIAL':
        seeds = []   # One frozen reference versus the compared model's deployable signal.
    out = {}
    for per in ('all', '2023-24', '2025-26', '2023', '2024', '2025', '2026'):
        o = {}
        for met in ('RIC', 'IC'):
            if seeds:
                d = np.array([periods(daily[(u, x, s)])[per][met].mean() - periods(daily[(u, y, s)])[per][met].mean() for s in seeds])
                o[met] = {'mean': float(d.mean()), 'seeds': d.tolist(), 'improving': int((d > 0).sum()), 'n': len(d),
                          'p_t': float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 2 else None,
                          'p_wilcoxon': (float(stats.wilcoxon(d).pvalue) if d.any() else 1.0)
                          if len(d) >= (3 if a.threshold_dir else 6) else None}
                dd = (pd.concat([periods(daily[(u, x, s)])[per][met] for s in seeds], axis=1).mean(1) -
                      pd.concat([periods(daily[(u, y, s)])[per][met] for s in seeds], axis=1).mean(1))
            else:
                dd = periods(daily[(u, x, 'deploy')])[per][met] - periods(daily[(u, y, 'deploy')])[per][met]
                o[met] = {'mean': float(dd.mean())}
            o[met]['block'] = block_boot(dd.values, a.n_boot)
            dep = periods(daily[(u, x, 'deploy')])[per][met].mean() - periods(daily[(u, y, 'deploy')])[per][met].mean()
            o[met]['deploy_diff'] = float(dep)
        out[per] = o
    res['pairs'][f'{u}/{x}-{y}'] = out
    print(f'{u} {x}-{y}: dRIC all {out["all"]["RIC"]["mean"]:+.4f} [{out["all"]["RIC"].get("improving", "-")}/'
          f'{out["all"]["RIC"].get("n", "-")}] block p {out["all"]["RIC"]["block"]["p"]:.3f} | 2025-26 '
          f'{out["2025-26"]["RIC"]["mean"]:+.4f}', flush=True)

# Apply Holm separately to the model comparisons and the matched stopping-rule comparisons.
for family in (L.PRIMARY, protocol_pairs):
    fam = [f'{u}/{x}-{y}' for x, y, u in family]
    pv = np.array([res['pairs'][k]['all']['RIC']['p_t'] for k in fam])
    correction = 0.0
    for rank, i in enumerate(np.argsort(pv)):
        correction = max(correction, min(1.0, (len(pv) - rank) * pv[i]))
        res['pairs'][fam[i]]['all']['RIC']['p_holm'] = float(correction)
json.dump(res, open(f'{a.out}/predictions.json', 'w'), indent=1)
pd.concat({f'{u}|{n}|{s}': df for (u, n, s), df in daily.items()}, names=['key']).to_pickle(f'{a.out}/daily_ic.pkl')
print('written', f'{a.out}/predictions.json')
