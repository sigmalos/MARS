"""Round-5: robust re-selection on the validation surfaces of select_margins.py. The single-cell argmax is unstable
(the shuffled-sigma control reaches +0.4 cost-IR at isolated cells), so every parameter is chosen as the argmax of
the cost-IR averaged over the 3x3 neighbourhood of grid cells (edges: available neighbours). Validation only."""
import itertools, json, sys
import numpy as np
from select_margins import GAMMAS, TAUS, QS, UNC
J = json.load(open(sys.argv[1]))
A, B = J['A'], J['B']


def smooth_argmax(xs, ys, f):
    M = np.array([[f(x, y) for y in ys] for x in xs])
    S = np.zeros_like(M)
    for i, j in itertools.product(range(len(xs)), range(len(ys))):
        S[i, j] = M[max(0, i - 1):i + 2, max(0, j - 1):j + 2].mean()
    i, j = np.unravel_index(np.argmax(S), S.shape)
    return xs[i], ys[j], float(M[i, j]), float(S[i, j])


sel, info = {}, {}
# E2z: 1-D smoothing over tau
v = np.array([A[f'mu|{t}']['cost_IR'] for t in TAUS])
sv = np.array([v[max(0, k - 1):k + 2].mean() for k in range(len(v))])
sel['E2z_tau'] = TAUS[int(np.argmax(sv))]
info['E2z'] = (float(v[np.argmax(sv)]), float(sv.max()))
for u in UNC:
    g, t, raw, sm = smooth_argmax(GAMMAS, TAUS, lambda g, t: A[f'F|{u}|{g}|{t}']['cost_IR'])
    sel[f'F_{u}'] = {'gamma': g, 'tau': t}
    info[f'F_{u}'] = (raw, sm)
for n in ['mu', 'F|sig', 'F|hv20']:
    for c in ['impIC', 'sdmu', 'mkthv', 'consensus', 'impIC_tshuf']:
        q, t, raw, sm = smooth_argmax(QS, TAUS, lambda q, t: B[f'{n}|G|{c}|{q}|{t}']['cost_IR'])
        sel[f'{n}+G_{c}'] = {'q': q, 'tau': t}
        info[f'{n}+G_{c}'] = (raw, sm)
sel['_note'] = 'smoothed (3x3 neighbourhood) argmax of validation cost-IR; gamma of F|sig / F|hv20 in pass B = pass-A argmax'
sel['_passB_gamma'] = {'sig': J['selected']['F_sig']['gamma'], 'hv20': J['selected']['F_hv20']['gamma']}
for k, (r, s) in info.items():
    print(f'{k:24s} {json.dumps(sel[k] if k != "E2z" else sel["E2z_tau"]):32s} cell {r:.3f} smoothed {s:.3f}')
json.dump({'A': A, 'B': B, 'selected': sel, 'selected_argmax': J['selected']}, open(sys.argv[2], 'w'), indent=1)
