"""Summary of run_qlib_backtest.py: cost-IR mean±std per strategy and paired differences (Δ [wins/10] p_t).
Usage: python scripts/r05_uncertainty/report_qlib.py results/r05_uncertainty/qlib_backtest.json out.md"""
import json, sys
import numpy as np
from scipy.stats import ttest_rel
Q = json.load(open(sys.argv[1]))
CELLS = [(u, s) for u in ['csi300', 'csi800'] for s in ['eval', 'oos']]
CN = {'eval': '2020–22', 'oos': '2023+'}
NAMES = list(next(iter(Q.values())))
PAIRS = [('E2z', 'E1'), ('F_sig', 'E2z'), ('F_sig@1', 'E2z'), ('F_sig', 'F_hv20'), ('G_impIC', 'E2z'), ('G_impIC', 'E1'),
         ('G_consensus', 'E2z'), ('F_sig+G_impIC', 'E2z'), ('F_sig+G_impIC', 'F_hv20+G_mkthv')]
L = []
for tag, mn in [('ic', 'Base-1'), ('base', 'MASTER')]:
    get = lambda u, s, n, m='cost_IR': np.array([Q[f'{tag}|{u}|{s}|{k}'][n][m] for k in range(10) if f'{tag}|{u}|{s}|{k}' in Q])
    L.append(f'\n### Qlib backtest_daily, {mn}: cost-IR mean±std (cost-AR, turnover)\n')
    L.append('| strategy | ' + ' | '.join(f'{u} {CN[s]}' for u, s in CELLS) + ' |')
    L.append('|---|---|---|---|---|')
    for n in NAMES:
        L.append(f'| {n} | ' + ' | '.join(f"{get(u,s,n).mean():.2f}±{get(u,s,n).std():.2f} ({get(u,s,n,'cost_AR').mean()*100:.1f}%, {get(u,s,n,'turnover').mean():.3f})" for u, s in CELLS) + ' |')
    L.append(f'\n{mn}: paired cost-IR differences (Δ [wins] p_t)\n')
    L.append('| comparison | ' + ' | '.join(f'{u} {CN[s]}' for u, s in CELLS) + ' |')
    L.append('|---|---|---|---|---|')
    for a, b in PAIRS:
        cs = []
        for u, s in CELLS:
            A, B = get(u, s, a), get(u, s, b)
            d = A - B
            cs.append(f'{d.mean():+.2f} [{(d>0).sum()}/{len(d)}] {ttest_rel(A,B).pvalue:.3f}')
        L.append(f'| {a} − {b} | ' + ' | '.join(cs) + ' |')
open(sys.argv[2], 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
