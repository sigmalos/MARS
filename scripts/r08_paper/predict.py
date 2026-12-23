"""Paper trading, step 2: predictions of the frozen models (paper_lib.MODELS) on one dataset.

For every model / seed / epoch (6..14) the raw prediction of every sample is stored; signals are formed later
(paper_lib.seed_signal / deploy_signal). Rolling models use the checkpoint of the signal day's year (y<Y>, trained up
to late Y-1); a missing checkpoint is an error (retrain first).
Output <out>/<set>_<universe>_<model>.npz: instrument, datetime, label_raw, pred [n_seeds, n_epochs, n] float32.
Usage: python scripts/r08_paper/predict.py --data /data/dataset/MARS/MARS_paper/2026-12-02 --set fwd --universe csi300 --models S-MASTER,S-MARS,...
"""
from pathlib import Path
import argparse, os, pickle, sys, time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_lib as L
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--data', required=True, help='directory with <universe>_dl_test.pkl')
p.add_argument('--rel', default='', help='relation directory (default = --data)')
p.add_argument('--set', required=True, help='name of the output set, e.g. fwd_2026-12-02 or oos')
p.add_argument('--universe', default='csi300')
p.add_argument('--models', default='S-MASTER,S-MARS,R-MASTER,R-MARS,R-DEC,OFFICIAL')
p.add_argument('--lo', default=None)
p.add_argument('--hi', default=None)
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--out', default=os.path.join(L.PAPER_OUT, 'predictions'))
a = p.parse_args()
torch.set_num_threads(4)
u = a.universe
os.makedirs(a.out, exist_ok=True)
ds = pickle.load(open(f'{a.data}/{u}_dl_test.pkl', 'rb'))
rel.attach(ds, a.rel or a.data, u, 'test', returns=True)
t0 = time.time()
for name in a.models.split(','):
    spec = L.MODELS[name]
    if u not in spec['universes']:
        continue
    model = L.build_model(name, u, seed=0, gpu=a.gpu)
    db = model.batches(ds, (a.lo, a.hi))
    ix = db.index()
    dt = ix.get_level_values('datetime')
    years = sorted(set(dt.year)) if spec.get('rolling') else [None]
    epochs = spec.get('epochs', L.EPOCHS)
    P = np.full((len(spec['seeds']), len(epochs), db.n), np.nan, np.float32)
    for y in years:
        # rows of this model year (rolling) / all rows; evaluate on the day range of that year only
        rng = (a.lo, a.hi) if y is None else (max(a.lo or '', f'{y}-01-01'), min(a.hi or '9999', f'{y}-12-31'))
        sel = np.ones(db.n, bool) if y is None else np.asarray(dt.year == y)
        for i, s in enumerate(spec['seeds']):
            for j, e in enumerate(epochs):
                f = L.ckpt_path(name, u, s, e, y)
                if not os.path.exists(f):
                    raise FileNotFoundError(f'{name}: checkpoint {f} missing (rolling model for {y} not trained?)')
                model.load_param(f)
                _, out = model.evaluate(ds, date_range=rng)
                P[i, j, sel] = out[spec['out']]
    assert np.isfinite(P).all()
    lab = np.concatenate([db.get(k)[0][:, -1, -1].numpy() for k in range(len(db))])
    fn = f'{a.out}/{a.set}_{u}_{name}.npz'
    np.savez_compressed(fn + '.tmp.npz', instrument=np.asarray(ix.get_level_values('instrument')).astype('U12'),
                        datetime=dt.values.astype('datetime64[D]'), label_raw=lab.astype(np.float32), pred=P)
    os.replace(fn + '.tmp.npz', fn)
    print(f'{name} {u} {a.set}: {P.shape} days {dt.nunique()} {dt.min().date()}..{dt.max().date()} '
          f'({time.time() - t0:.0f}s)', flush=True)
