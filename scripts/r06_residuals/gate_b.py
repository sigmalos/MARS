"""Round-6 Phase B gate (plan 4, section 4): residual heads on the frozen MASTER, calibrated on 2018, evaluated on
2019. Gate: mean (2 seeds) dRankIC(real - frozen) >= 0.0010, both seeds > 0, mean RankICIR not lower, and real mean
RankIC above both light controls (stock, rand). Also locks the control with the higher 2019 mean RankIC.
Usage: python scripts/r06_residuals/gate_b.py results/r06_residuals <master tag>
"""
import json, sys
import numpy as np
from scipy.stats import ttest_rel

D, TAG = sys.argv[1], sys.argv[2]
SEEDS = [0, 1]
R = {s: json.load(open(f'{D}/resid_{TAG}_csi300_{s}.json')) for s in SEEDS}
Dl = {s: np.load(f'{D}/resid_{TAG}_csi300_{s}_daily.npz') for s in SEEDS}
heads = ['base', 'real', 'stock', 'rand']
out = {'tag': TAG, 'per_seed': {}, 'mean': {}}
for h in heads:
    for m in ['IC', 'RIC', 'ICIR', 'RICIR']:
        out['mean'].setdefault(h, {})[m] = float(np.mean([R[s][h]['v2019'][m] for s in SEEDS]))
        out['mean'][h][f'{m}_2018'] = float(np.mean([R[s][h]['v2018'][m] for s in SEEDS]))
for s in SEEDS:
    out['per_seed'][s] = {h: {'RIC': R[s][h]['v2019']['RIC'], 'IC': R[s][h]['v2019']['IC'], 'RICIR': R[s][h]['v2019']['RICIR'],
                              'RIC_2018': R[s][h]['v2018']['RIC']} for h in heads}
    out['per_seed'][s]['neutral_max_abs_diff'] = R[s]['neutral_max_abs_diff']
    out['per_seed'][s]['time'] = R[s]['time']
    for h in ['real', 'stock', 'rand']:
        d = Dl[s][h] - Dl[s]['base']
        out['per_seed'][s][f'{h}_daily_t'] = float(d.mean() / d.std(ddof=1) * np.sqrt(len(d)))
dR = {s: R[s]['real']['v2019']['RIC'] - R[s]['base']['v2019']['RIC'] for s in SEEDS}
M = out['mean']
gate = {'mean_dRIC>=0.001': np.mean(list(dR.values())) >= 0.001, 'both_seeds>0': all(v > 0 for v in dR.values()),
        'RICIR_not_lower': M['real']['RICIR'] >= M['base']['RICIR'],
        'real>stock': M['real']['RIC'] > M['stock']['RIC'], 'real>rand': M['real']['RIC'] > M['rand']['RIC']}
out.update(dRIC_real={str(k): float(v) for k, v in dR.items()}, mean_dRIC_real=float(np.mean(list(dR.values()))),
           gate={k: bool(v) for k, v in gate.items()}, pass_=bool(all(gate.values())),
           locked_control='stock' if M['stock']['RIC'] >= M['rand']['RIC'] else 'rand')
for h in heads:
    print(f"{h:6s} 2019 RIC {M[h]['RIC']:.4f} IC {M[h]['IC']:.4f} RICIR {M[h]['RICIR']:.4f} ICIR {M[h]['ICIR']:.4f} | 2018(in-sample) RIC {M[h]['RIC_2018']:.4f}"
          + ('' if h == 'base' else '  dRIC seeds ' + ' '.join(f"{R[s][h]['v2019']['RIC'] - R[s]['base']['v2019']['RIC']:+.4f}" for s in SEEDS)))
print('gate', out['gate'], 'PASS', out['pass_'], 'locked control', out['locked_control'])
json.dump(out, open(f'{D}/gate_b.json', 'w'), indent=1)
