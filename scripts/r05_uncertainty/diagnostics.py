"""Round-5 step 0: zero-training diagnostics on the validation years only (csi300 Base-1, fold3 = 2018,
fold4 = 2019, seeds 0-2). Where could the decoupled uncertainty change a return forecast?

 A  stock level: does the forecast's reliability (slope of y on z(mu), within-bucket RankIC) depend on
    sigma (two-stage), HV20, sigma residualised on HV20, the snapshot dispersion over epochs, the seed dispersion?
 B  score variants: top-30 return / RankIC of mu, mu/sigma, mu*sigma, mu +- k*sigma
 C  day level: does a day-level confidence (model-implied IC, mean sigma, sd(mu), consensus) predict the day's
    RankIC / top-30 excess return?
Output: JSON with every number (results/r05_uncertainty/diagnostics.json).
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
import forecasts as L

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/r05_uncertainty/diagnostics.json'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
NQ = 5


def resid_rank(u, v, G):
    """rank of u residualised on rank of v within each day (linear on percentile ranks)."""
    ru, rv = L.rankday(u, G), L.rankday(v, G)
    out = np.full(len(u), np.nan)
    for s, e in G:
        a, b = ru[s:e], rv[s:e]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 5:
            c = np.polyfit(b[ok], a[ok], 1)
            out[s:e][ok] = a[ok] - np.polyval(c, b[ok])
    return out


def bucket_stats(d, u):
    r = L.rankday(u, d['G'])
    res = {q: {'slope_num': 0., 'slope_den': 0., 'ric': [], 'absy': [], 'top_y': []} for q in range(NQ)}
    for s, e in d['G']:
        y, z, rr = d['y'][s:e], d['zmu'][s:e], r[s:e]
        ok = np.isfinite(y) & np.isfinite(z) & np.isfinite(rr)
        y, z, rr = y[ok], z[ok], rr[ok]
        q = np.minimum((rr * NQ).astype(int), NQ - 1)
        for k in range(NQ):
            m = q == k
            if m.sum() < 10:
                continue
            yy, zz = y[m] - y[m].mean(), z[m] - z[m].mean()
            res[k]['slope_num'] += (yy * zz).sum()
            res[k]['slope_den'] += (zz * zz).sum()
            res[k]['ric'].append(spearmanr(z[m], y[m])[0])
            res[k]['absy'].append(np.abs(y[m]).mean())
    return {k: {'slope': v['slope_num'] / v['slope_den'], 'RankIC': float(np.mean(v['ric'])),
                'mean_abs_y': float(np.mean(v['absy']))} for k, v in res.items()}


def interaction(d, u):
    """per-day OLS  y ~ z(mu) + z(mu)*c(u) + c(u),  c(u) = centred percentile rank; mean and t over days of the
    interaction coefficient (positive: the forecast is more informative for high-u stocks)."""
    r = L.rankday(u, d['G']) - 0.5
    co = []
    for s, e in d['G']:
        y, z, rr = d['y'][s:e], d['zmu'][s:e], r[s:e]
        ok = np.isfinite(y) & np.isfinite(z) & np.isfinite(rr)
        X = np.column_stack([np.ones(ok.sum()), z[ok], z[ok] * rr[ok], rr[ok]])
        co.append(np.linalg.lstsq(X, y[ok], rcond=None)[0])
    co = np.array(co)
    return {'b_mu': float(co[:, 1].mean()), 'b_int': float(co[:, 2].mean()),
            't_int': float(co[:, 2].mean() / (co[:, 2].std(ddof=1) / np.sqrt(len(co)))), 'b_u': float(co[:, 3].mean())}


def top_metrics(d, score):
    t30, ric = [], []
    for s, e in d['G']:
        sc, y, yr = score[s:e], d['y'][s:e], d['yraw'][s:e]
        ok = np.isfinite(sc) & np.isfinite(y)
        top = np.argsort(-sc[ok])[:30]
        t30.append(yr[ok][top].mean() - yr[ok].mean())
        ric.append(spearmanr(sc[ok], y[ok])[0])
    return {'TOP30': float(np.mean(t30)), 'RankIC': float(np.mean(ric))}


def day_table(d, extra):
    rows = []
    for k, (s, e) in enumerate(d['G']):
        y, mu, sig, z, yr = d['y'][s:e], d['mu'][s:e], d['sig'][s:e], d['zmu'][s:e], d['yraw'][s:e]
        ok = np.isfinite(y)
        top = np.argsort(-z[ok])[:30]
        sdm = mu[ok].std()
        row = {'RankIC': spearmanr(z[ok], y[ok])[0], 'TOP30': yr[ok][top].mean() - yr[ok].mean(),
               'implied_IC': sdm / np.sqrt(sdm ** 2 + np.mean(sig[ok] ** 2)), 'mean_sig': np.mean(sig[ok]),
               'sd_mu': sdm, 'mean_epo': np.mean(d['epo'][s:e][ok]), 'top_sig': np.mean(sig[ok][top]),
               'mean_hv': np.nanmean(d['hv20'][s:e][ok])}
        for name, arr in extra.items():
            row[name] = np.nanmean(arr[s:e][ok])
        rows.append(row)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


R = {'A': {}, 'B': {}, 'C': {}}
runs = [(f, sd) for f in ['fold3', 'fold4'] for sd in [0, 1, 2]]
for f, sd in runs:
    d = L.load_run('ic', 'csi300', f, sd, 'eval')
    seedsd, _ = L.seed_dispersion('ic', 'csi300', f, [0, 1, 2, 3, 4], 'eval', d['G'])
    U = {'sig': d['sig'], 'hvsig': d['hvsig'], 'hv20': d['hv20'], 'sig_resid_hv': resid_rank(d['sig'], d['hv20'], d['G']),
         'epo': d['epo'], 'seedsd': seedsd, 'abs_zmu': np.abs(d['zmu'])}
    key = f'{f}_{sd}'
    R['A'][key] = {u: {'buckets': bucket_stats(d, v), 'interaction': interaction(d, v)} for u, v in U.items()}
    print(key, {u: round(R['A'][key][u]['interaction']['b_int'], 4) for u in U}, flush=True)
    sc = {'mu': d['mu'], 'mu/sig': d['mu'] / d['sig'], 'mu*sig': d['mu'] * d['sig'], 'mu/hvsig': d['mu'] / d['hvsig'],
          'mu*hvsig': d['mu'] * d['hvsig']}
    for k in [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]:
        sc[f'mu{k:+}sig'] = d['mu'] + k * d['sig']
    R['B'][key] = {n: top_metrics(d, v) for n, v in sc.items()}
    T = day_table(d, {'seedsd': seedsd})
    R['C'][key] = {c: {t: float(spearmanr(T[c], T[t])[0]) for t in ['RankIC', 'TOP30']} for c in T if c not in ('RankIC', 'TOP30')}


def avg(dct):
    keys = list(dct)
    first = dct[keys[0]]
    if isinstance(first, dict):
        return {k: avg({kk: dct[kk][k] for kk in keys}) for k in first}
    return float(np.mean([dct[k] for k in keys]))


R['mean'] = {k: avg(R[k]) for k in ['A', 'B', 'C']}
json.dump(R, open(OUT, 'w'), indent=1, default=float)
M = R['mean']
print('\n== A: interaction coefficient (y ~ zmu + zmu*rank(u)), per-day mean; bucket slopes q1..q5 ==')
for u, v in M['A'].items():
    print(f"{u:14s} b_int {v['interaction']['b_int']:+.4f} t {v['interaction']['t_int']:+.2f}  slopes",
          ' '.join(f"{v['buckets'][q]['slope']:.3f}" for q in range(NQ)), ' RankIC',
          ' '.join(f"{v['buckets'][q]['RankIC']:.3f}" for q in range(NQ)))
print('\n== B: score variants ==')
for n, v in M['B'].items():
    print(f"{n:14s} TOP30 {v['TOP30']*100:.3f}%  RankIC {v['RankIC']:.4f}")
print('\n== C: day-level Spearman with daily RankIC / TOP30 ==')
for c, v in M['C'].items():
    print(f"{c:12s} {v['RankIC']:+.3f} {v['TOP30']:+.3f}")
