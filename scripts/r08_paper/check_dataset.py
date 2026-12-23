"""Paper trading: consistency check of a forward build (scripts/r08_paper/build_dataset.py) against a reference build on the
overlapping sample days: identical sample set, max |feature diff|, labels, CSRC ids, corr10, 60-day return windows.
Usage: python scripts/r08_paper/check_dataset.py --new /data/dataset/MARS/MARS_paper/2026-12-02 [--ref_data ... --ref_rel ...] [--lo --hi]
"""
from pathlib import Path
import argparse, json, pickle, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mars.base_model import DayBatches
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--new', required=True)
p.add_argument('--ref_data', default='/data/dataset/MASTER/MASTER_oos/opensource')
p.add_argument('--ref_rel', default='/data/dataset/MASTER/MASTER_oos_relations/csrc_backfill_20261130')
p.add_argument('--universes', default='csi300,csi800')
p.add_argument('--lo', default='2026-09-01')
p.add_argument('--hi', default='2026-11-10')
p.add_argument('--tol', type=float, default=1e-4)
a = p.parse_args()

out = {}
for u in a.universes.split(','):
    f = pickle.load(open(f'{a.new}/{u}_dl_test.pkl', 'rb'))
    rel.attach(f, a.new, u, 'test', returns=True)
    o = pickle.load(open(f'{a.ref_data}/{u}_dl_test.pkl', 'rb'))
    rel.attach(o, a.ref_rel, u, 'test', returns=True)
    df, do = DayBatches(f, (a.lo, a.hi)), DayBatches(o, (a.lo, a.hi))
    same = len(df.index()) == len(do.index()) and bool((df.index() == do.index()).all())
    r = {'days': len(df), 'samples': int(df.n), 'same_samples': same}
    if same:
        fx, lab, ind, cor, ret = 0.0, 0.0, 0, 0, 0.0
        for k in range(len(df)):
            xf, inf = df.get(k)
            xo, ino = do.get(k)
            fx = max(fx, float((xf[:, :, :-1] - xo[:, :, :-1]).abs().max()))
            lf, lo = xf[:, -1, -1].numpy(), xo[:, -1, -1].numpy()
            m = np.isfinite(lf) & np.isfinite(lo)
            lab = max(lab, float(np.abs(lf[m] - lo[m]).max()) if m.any() else 0.0)
            ind += int((inf['rel']['csrc'] != ino['rel']['csrc']).sum())
            cor += int((inf['rel']['corr10'] != ino['rel']['corr10']).sum())
            cf, co = inf['rel']['cal_idx'][0], ino['rel']['cal_idx'][0]
            wa = inf['ret'][cf - 60:cf][:, inf['rel']['inst_idx']]
            wb = ino['ret'][co - 60:co][:, ino['rel']['inst_idx']]
            assert (np.isnan(wa) == np.isnan(wb)).all(), 'return windows differ in missing values'
            ret = max(ret, float(np.nanmax(np.abs(wa - wb))))
        r.update(max_feature_diff=fx, max_label_diff=lab, csrc_diffs=ind, corr10_diffs=cor, max_ret60_diff=ret)
        r['ok'] = fx <= a.tol and lab <= a.tol and ind == 0 and cor == 0 and ret <= a.tol
    else:
        r['ok'] = False
    out[u] = r
    print(u, json.dumps(r), flush=True)
json.dump(out, open(f'{a.new}/check.json', 'w'), indent=1)
sys.exit(0 if all(r['ok'] for r in out.values()) else 1)
