"""Summaries of sensitivity.py (descriptive): cost-IR differences vs the same rule on mu, gate vs random days,
forecast metrics of the HV-orthogonal part of sigma. Usage: python scripts/r05_uncertainty/report_sensitivity.py results/r05_uncertainty/sensitivity.pkl out.md"""
import pickle, sys
import numpy as np
from scipy.stats import ttest_rel

D = pickle.load(open(sys.argv[1], 'rb'))
MODELS = {'ic': 'Base-1', 'base': 'MASTER'}
CELLS = [(u, s) for u in ['csi300', 'csi800'] for s in ['eval', 'oos']]
CN = {'eval': '2020–22', 'oos': '2023+'}


def cell(tag, u, s, a, b, part='bt', m='cost_IR'):
    A = np.array([D[(tag, u, s, k)][part][a][m] for k in range(10)])
    B = np.array([D[(tag, u, s, k)][part][b][m] for k in range(10)])
    dd = A - B
    p = ttest_rel(A, B).pvalue if dd.std() > 0 else 1.0
    return f'{dd.mean():+.2f} [{(dd > 0).sum()}] {p:.3f}' if part == 'bt' else f'{dd.mean():+.4f} [{(dd > 0).sum()}]'


L = []
for tag, mn in MODELS.items():
    L.append(f'\n### {mn}: cost-IR difference vs the same rule on mu  (Δ [wins/10] p_t)\n')
    L.append('| score | rule | ' + ' | '.join(f'{u} {CN[s]}' for u, s in CELLS) + ' |')
    L.append('|---|---|---|---|---|---|')
    for t in [0.0, 1.5]:
        base = f'mu|tau{t}'
        L.append(f'| mu (abs. cost-IR) | tau={t} | ' + ' | '.join(f"{np.mean([D[(tag, u, s, k)]['bt'][base]['cost_IR'] for k in range(10)]):.2f}" for u, s in CELLS) + ' |')
        for sc in ['sig|0.5', 'sig|1', 'sig|2', 'hv20|0.5', 'hv20|1', 'hv20|2', 'sigperp|1', 'sigperp|2', 'sigperp|4', 'sig_shuf|1', 'sig_shuf|2']:
            L.append(f'| {sc} | tau={t} | ' + ' | '.join(cell(tag, u, s, f'{sc}|tau{t}', base) for u, s in CELLS) + ' |')
    L.append(f'\n### {mn}: day gate (n_max = 0 on low-confidence days) vs random days with the same frequency\n')
    L.append('| gate | q | ' + ' | '.join(f'{u} {CN[s]}' for u, s in CELLS) + ' |')
    L.append('|---|---|---|---|---|---|')
    for q in [0.3, 0.5, 0.7]:
        L.append(f'| random (abs.) | {q} | ' + ' | '.join(f"{np.mean([D[(tag, u, s, k)]['bt'][f'G|random|{q}']['cost_IR'] for k in range(10)]):.2f}" for u, s in CELLS) + ' |')
        for c in ['impIC', 'sdmu', 'consensus']:
            L.append(f'| {c} − random | {q} | ' + ' | '.join(cell(tag, u, s, f'G|{c}|{q}', f'G|random|{q}') for u, s in CELLS) + ' |')
        L.append(f'| random − E1 | {q} | ' + ' | '.join(cell(tag, u, s, f'G|random|{q}', 'mu|tau0.0') for u, s in CELLS) + ' |')
    L.append(f'\n### {mn}: forecast change vs mu (IC Δ [wins]; TOP30 Δ in %/5d [wins]) and interaction of the HV-orthogonal sigma\n')
    L.append('| score | ' + ' | '.join(f'{u} {CN[s]} IC' for u, s in CELLS) + ' | ' + ' | '.join(f'{u} {CN[s]} TOP30' for u, s in CELLS) + ' |')
    L.append('|' + '---|' * 9)
    for sc in ['sig|1', 'hv20|1', 'sigperp|1', 'sigperp|2', 'sigperp|4']:
        ics = [cell(tag, u, s, sc, 'mu', 'forecast', 'IC') for u, s in CELLS]
        t30 = []
        for u, s in CELLS:
            A = np.array([D[(tag, u, s, k)]['forecast'][sc]['TOP30'] - D[(tag, u, s, k)]['forecast']['mu']['TOP30'] for k in range(10)]) * 100
            t30.append(f'{A.mean():+.3f} [{(A > 0).sum()}]')
        L.append(f'| {sc} | ' + ' | '.join(ics + t30) + ' |')
    L.append('| b_int(sigperp) (t) | ' + ' | '.join(
        f"{np.mean([D[(tag, u, s, k)]['interaction']['sigperp']['b_int'] for k in range(10)]):+.3f} ({np.mean([D[(tag, u, s, k)]['interaction']['sigperp']['t_int'] for k in range(10)]):+.1f})"
        for u, s in CELLS) + ' | | | | |')
open(sys.argv[2], 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
