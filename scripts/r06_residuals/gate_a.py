"""Round-6 Phase A gate (plan 4, section 3): full-cross-section training vs official crop-first training, per
architecture, CSI300 fold-3 checkpoints (train <= 2017-12-22), evaluated on 2018 and 2019, seeds 0 / 1.
Gate per architecture: equal-weighted mean (2 seeds x 2 years) dRankIC >= 0.0010; both year means (over seeds) > 0;
both seed means (over years) > 0; mean RankICIR over the combined 2018+2019 dates not lower.
Usage: python scripts/r06_residuals/gate_a.py results/r06_residuals > results/r06_residuals/gate_a.txt
"""
import json, sys
import numpy as np
from scipy.stats import rankdata

D = sys.argv[1]
SEEDS, YEARS = [0, 1], ['v2018', 'v2019']
ARCH = {'MASTER': ('master_official', 'master_full'), 'Base-1': ('ic_official', 'ic_full')}


def daily(tag, seed):
    z = np.load(f'{D}/{tag}_csi300_{seed}_preds.npz')
    out = {}
    for y in YEARS:
        p, l, dt = z[y].astype(np.float64), z[f'{y}_label'].astype(np.float64), z[f'{y}_dt']
        _, st = np.unique(dt, return_index=True)
        ic, ric = [], []
        for s, e in zip(st, list(st[1:]) + [len(dt)]):
            ok = np.isfinite(l[s:e])
            pp, ll = p[s:e][ok], l[s:e][ok]
            ic.append(np.corrcoef(pp, ll)[0, 1])
            ric.append(np.corrcoef(rankdata(pp), rankdata(ll))[0, 1])
        out[y] = (np.array(ic), np.array(ric))
    return out


def ir(x):
    return x.mean() / x.std()


R = {}
res = {}
for arch, (off, full) in ARCH.items():
    T = {t: {s: daily(t, s) for s in SEEDS} for t in (off, full)}
    tab = {}
    for t in (off, full):
        tab[t] = {'RIC': {(s, y): T[t][s][y][1].mean() for s in SEEDS for y in YEARS},
                  'IC': {(s, y): T[t][s][y][0].mean() for s in SEEDS for y in YEARS},
                  'RICIR_comb': {s: ir(np.concatenate([T[t][s][y][1] for y in YEARS])) for s in SEEDS},
                  'ICIR_comb': {s: ir(np.concatenate([T[t][s][y][0] for y in YEARS])) for s in SEEDS}}
    dR = {k: tab[full]['RIC'][k] - tab[off]['RIC'][k] for k in tab[off]['RIC']}
    dI = {k: tab[full]['IC'][k] - tab[off]['IC'][k] for k in tab[off]['IC']}
    year_mean = {y: np.mean([dR[(s, y)] for s in SEEDS]) for y in YEARS}
    seed_mean = {s: np.mean([dR[(s, y)] for y in YEARS]) for s in SEEDS}
    mean = float(np.mean(list(dR.values())))
    ricir_off = float(np.mean(list(tab[off]['RICIR_comb'].values())))
    ricir_full = float(np.mean(list(tab[full]['RICIR_comb'].values())))
    gate = {'mean_dRIC>=0.001': mean >= 0.001, 'year_means>0': all(v > 0 for v in year_mean.values()),
            'seed_means>0': all(v > 0 for v in seed_mean.values()), 'RICIR_not_lower': ricir_full >= ricir_off}
    res[arch] = {'tab': {t: {m: {str(k): float(v) for k, v in d.items()} for m, d in tab[t].items()} for t in tab},
                 'dRIC': {str(k): float(v) for k, v in dR.items()}, 'dIC': {str(k): float(v) for k, v in dI.items()},
                 'mean_dRIC': mean, 'mean_dIC': float(np.mean(list(dI.values()))),
                 'year_mean_dRIC': {k: float(v) for k, v in year_mean.items()},
                 'seed_mean_dRIC': {str(k): float(v) for k, v in seed_mean.items()},
                 'RICIR_comb': {'official': ricir_off, 'full': ricir_full},
                 'ICIR_comb': {'official': float(np.mean(list(tab[off]['ICIR_comb'].values()))),
                               'full': float(np.mean(list(tab[full]['ICIR_comb'].values())))},
                 'RIC_2019': {'official': float(np.mean([tab[off]['RIC'][(s, 'v2019')] for s in SEEDS])),
                              'full': float(np.mean([tab[full]['RIC'][(s, 'v2019')] for s in SEEDS]))},
                 'gate': gate, 'pass': all(gate.values())}
    print(f'== {arch}: {full} - {off}')
    print('  RankIC   ' + '  '.join(f'{t}: ' + ' '.join(f's{s}/{y[1:]} {tab[t]["RIC"][(s, y)]:.4f}' for s in SEEDS for y in YEARS) for t in (off, full)))
    print('  dRankIC  ' + ' '.join(f's{s}/{y[1:]} {dR[(s, y)]:+.4f}' for s in SEEDS for y in YEARS) + f'  mean {mean:+.4f}')
    print('  dIC      ' + ' '.join(f's{s}/{y[1:]} {dI[(s, y)]:+.4f}' for s in SEEDS for y in YEARS) + f'  mean {res[arch]["mean_dIC"]:+.4f}')
    print(f'  year means {year_mean}  seed means {seed_mean}')
    print(f'  RankICIR (2018+2019) official {ricir_off:.4f} full {ricir_full:.4f}; ICIR {res[arch]["ICIR_comb"]}')
    print(f'  gate {gate} -> PASS={res[arch]["pass"]}')
dd = res['Base-1']['mean_dRIC'] - res['MASTER']['mean_dRIC']
res['diff_in_diff_dRIC'] = float(dd)
print(f'difference of differences (Base-1 - MASTER) mean dRankIC: {dd:+.4f}')
passed = [k for k in ARCH if res[k]['pass']]
if len(passed) == 2:
    r = {k: res[k]['RIC_2019']['full'] for k in passed}
    win = 'MASTER' if r['MASTER'] >= r['Base-1'] - 0.0003 else 'Base-1'
else:
    win = passed[0] if passed else None
res['A_candidate'] = win
print('Phase-A candidate:', win)
json.dump(res, open(f'{D}/gate_a.json', 'w'), indent=1)
