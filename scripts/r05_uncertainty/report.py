"""Round-5 step 4: statistics of the one-shot evaluation (evaluate.py output).
Paired by seed: mean difference, [improving seeds / 10], paired t-test p, Wilcoxon p; Holm over the main family
(within each model x universe x period); 20-day block bootstrap of the IR difference of the seed-mean daily net
active return series. Writes markdown tables + JSON.
Usage: python scripts/r05_uncertainty/report.py results/r05_uncertainty/evaluation.pkl results/r05_uncertainty
"""
import json, os, pickle, sys
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

D = pickle.load(open(sys.argv[1], 'rb'))
OUTD = sys.argv[2]
RUNS = D['runs']
MODELS = {'ic': 'Base-1', 'base': 'MASTER'}
UNIS = ['csi300', 'csi800']
SETS = {'eval': '2020–22', 'oos': '2023+'}
SEEDS = range(10)
MAIN = [('F_sig', 'E2z'), ('F_sig@1', 'E2z'), ('G_impIC', 'E2z'), ('F_sig+G_impIC', 'E2z'), ('G_consensus', 'E2z'),
        ('F_sig+G_consensus', 'E2z')]
CTRL = [('E2z', 'E1'), ('F_sig', 'F_hv20'), ('F_sig', 'F_hvsig'), ('F_sig', 'F_sig_shuf'), ('F_sig@1', 'F_hv20@1'),
        ('E0+F_sig', 'E0'), ('E0+F_sig@1', 'E0'), ('E0+F_hv20@1', 'E0'), ('F_sig@1', 'E1'), ('F_hv20@1', 'E2z'),
        ('G_impIC', 'G_impIC_tshuf'), ('G_impIC', 'G_sdmu'), ('G_impIC', 'G_mkthv'), ('G_consensus', 'G_impIC_tshuf'),
        ('F_sig+G_impIC', 'F_sig+G_impIC_tshuf'), ('F_sig+G_impIC', 'F_hv20+G_mkthv'), ('F_sig+G_consensus', 'F_hv20+G_consensus'),
        ('F_sig+G_impIC', 'F_sig')]


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    pt = float(ttest_rel(a, b).pvalue) if np.std(d) > 0 else 1.0
    try:
        pw = float(wilcoxon(a, b).pvalue)
    except ValueError:
        pw = 1.0
    return {'diff': float(d.mean()), 'wins': int((d > 0).sum()), 'p_t': pt, 'p_w': pw}


def holm(ps):
    order = np.argsort(ps)
    adj = np.zeros(len(ps))
    run = 0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def ir(r):
    return r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(252)


def block_boot(ra, rb, B=2000, L=20, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ra)
    obs = ir(ra) - ir(rb)
    nb = int(np.ceil(n / L))
    diffs = np.empty(B)
    for k in range(B):
        st = rng.randint(0, n - L + 1, nb)
        ix = (st[:, None] + np.arange(L)[None]).ravel()[:n]
        diffs[k] = ir(ra[ix]) - ir(rb[ix])
    return float(obs), float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))


def seedmean_daily(tag, uni, s, name):
    arr = np.stack([RUNS[(tag, uni, s, sd)]['daily'][name][0] for sd in SEEDS])
    return arr.mean(0)


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


summary = {'forecast': {}, 'bt': {}, 'tests': {}, 'interaction': {}, 'daycorr': {}}
md = []
FSC = ['mu', 'F|sig@1', 'F|sig', 'F|hv20@1', 'F|hv20', 'F|hvsig', 'F|sig_shuf']
for tag, mname in MODELS.items():
    for uni in UNIS:
        for s, sname in SETS.items():
            R = [RUNS[(tag, uni, s, sd)] for sd in SEEDS]
            key = f'{tag}|{uni}|{s}'
            # forecast
            F = {}
            for sc in FSC:
                F[sc] = {m: (float(np.mean([r['forecast'][sc][m] for r in R])), float(np.std([r['forecast'][sc][m] for r in R])))
                         for m in ['IC', 'RankIC', 'TOP30']}
                if sc != 'mu':
                    for m in ['IC', 'RankIC', 'TOP30']:
                        F[sc][f'd{m}'] = paired([r['forecast'][sc][m] for r in R], [r['forecast']['mu'][m] for r in R])
            summary['forecast'][key] = F
            summary['interaction'][key] = {u: {k: float(np.mean([r['interaction'][u][k] for r in R])) for k in ['b_mu', 'b_int', 't_int']}
                                           for u in ['sig', 'hv20', 'hvsig']}
            summary['daycorr'][key] = {c: float(np.mean([r['daycorr'][c] for r in R])) for c in R[0]['daycorr']}
            # backtests
            names = list(R[0]['bt'])
            summary['bt'][key] = {n: {m: (float(np.mean([r['bt'][n][m] for r in R])), float(np.std([r['bt'][n][m] for r in R])))
                                      for m in ['cost_IR', 'cost_AR', 'nocost_IR', 'cost_MDD', 'cost_vol', 'turnover']} for n in names}
            T = {}
            for a, b in MAIN + CTRL:
                t = paired([r['bt'][a]['cost_IR'] for r in R], [r['bt'][b]['cost_IR'] for r in R])
                t['boot_diff'], t['p_boot'] = block_boot(seedmean_daily(tag, uni, s, a), seedmean_daily(tag, uni, s, b))
                T[f'{a} - {b}'] = t
            adj = holm([T[f'{a} - {b}']['p_t'] for a, b in MAIN])
            for (a, b), h in zip(MAIN, adj):
                T[f'{a} - {b}']['p_holm'] = float(h)
            summary['tests'][key] = T

json.dump(summary, open(f'{OUTD}/report.json', 'w'), indent=1)

# ------------------------------------------------------------------ markdown tables
L = []
L.append('## Forecast metrics (score vs mu; mean over 10 seeds; Δ [wins/10] p_t)\n')
for tag, mname in MODELS.items():
    L.append(f'\n### {mname}\n')
    L.append('| score | ' + ' | '.join(f'{u} {SETS[s]} IC' for u in UNIS for s in SETS) + ' | ' + ' | '.join(f'{u} {SETS[s]} TOP30 (%/5d)' for u in UNIS for s in SETS) + ' |')
    L.append('|' + '---|' * 9)
    for sc in FSC:
        cells = []
        for m in ['IC', 'TOP30']:
            for u in UNIS:
                for s in SETS:
                    f = summary['forecast'][f'{tag}|{u}|{s}'][sc]
                    mul = 100 if m == 'TOP30' else 1
                    c = f'{f[m][0]*mul:.4f}' if m == 'IC' else f'{f[m][0]*mul:.3f}'
                    if sc != 'mu':
                        t = f[f'd{m}']
                        c += f" ({t['diff']*mul:+.4f} [{t['wins']}] {fmt_p(t['p_t'])})" if m == 'IC' else f" ({t['diff']*mul:+.3f} [{t['wins']}] {fmt_p(t['p_t'])})"
                    cells.append(c)
        L.append(f'| {sc} | ' + ' | '.join(cells) + ' |')

L.append('\n## Stock-level interaction b_int (y ~ z(mu) + z(mu)·rank(u)), mean over seeds (t over days, seed-mean)\n')
L.append('| model | universe | period | b_mu | b_int sig (t) | b_int hv20 (t) | b_int hvsig (t) |')
L.append('|---|---|---|---|---|---|---|')
for tag, mname in MODELS.items():
    for u in UNIS:
        for s in SETS:
            I = summary['interaction'][f'{tag}|{u}|{s}']
            L.append(f"| {mname} | {u} | {SETS[s]} | {I['sig']['b_mu']:.3f} | " + ' | '.join(f"{I[v]['b_int']:+.3f} ({I[v]['t_int']:+.1f})" for v in ['sig', 'hv20', 'hvsig']) + ' |')

L.append('\n## Day-level Spearman of confidence with the day\'s RankIC (mean over seeds)\n')
cs = list(summary['daycorr']['ic|csi300|eval'])
L.append('| model | universe | period | ' + ' | '.join(cs) + ' |')
L.append('|' + '---|' * (3 + len(cs)))
for tag, mname in MODELS.items():
    for u in UNIS:
        for s in SETS:
            dc = summary['daycorr'][f'{tag}|{u}|{s}']
            L.append(f'| {mname} | {u} | {SETS[s]} | ' + ' | '.join(f'{dc[c]:+.3f}' for c in cs) + ' |')

SHOW = ['E0', 'E1', 'E2z', 'E0+F_sig@1', 'E0+F_hv20@1', 'F_sig@1', 'F_hv20@1', 'F_sig', 'F_hvsig', 'F_hv20', 'F_sig_shuf',
        'G_impIC', 'G_consensus', 'G_sdmu', 'G_mkthv', 'G_impIC_tshuf', 'F_sig+G_impIC', 'F_sig+G_consensus',
        'F_sig+G_impIC_tshuf', 'F_hv20+G_mkthv', 'F_hv20+G_consensus', 'F_hv20+G_impIC']
for tag, mname in MODELS.items():
    L.append(f'\n## Vectorised backtest, {mname}: cost-IR mean±std (turnover)\n')
    L.append('| strategy | ' + ' | '.join(f'{u} {SETS[s]}' for u in UNIS for s in SETS) + ' |')
    L.append('|---|---|---|---|---|')
    for n in SHOW:
        cells = []
        for u in UNIS:
            for s in SETS:
                b = summary['bt'][f'{tag}|{u}|{s}'][n]
                cells.append(f"{b['cost_IR'][0]:.2f}±{b['cost_IR'][1]:.2f} ({b['turnover'][0]:.3f})")
        L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
    L.append(f'\n### {mname}: paired cost-IR differences  Δ [wins/10] p_t (Holm for main) / block-bootstrap p\n')
    L.append('| comparison | ' + ' | '.join(f'{u} {SETS[s]}' for u in UNIS for s in SETS) + ' |')
    L.append('|---|---|---|---|---|')
    for a, b in MAIN + CTRL:
        cells = []
        for u in UNIS:
            for s in SETS:
                t = summary['tests'][f'{tag}|{u}|{s}'][f'{a} - {b}']
                ph = f" H{fmt_p(t['p_holm'])}" if 'p_holm' in t else ''
                cells.append(f"{t['diff']:+.2f} [{t['wins']}] {fmt_p(t['p_t'])}{ph} / b{fmt_p(t['p_boot'])}")
        L.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
open(f'{OUTD}/report_tables.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
