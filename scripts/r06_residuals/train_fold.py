"""Round-6 Phase A runner: fixed 15-epoch training on training days <= 2017-12-22 (fold-3 split), evaluation of
2018 and 2019 only at the last epoch (no mid-training evaluation: eval consumes no randomness, so the weights are
identical to a run that evaluates every epoch). Saves the epoch-15 checkpoint and predictions of both years.

--full_xs : train on the full cross-section (extreme labels dropped only from the loss); otherwise official crop-first.
Usage: python scripts/r06_residuals/train_fold.py --tag master_official --seed 0 [--relations ind,dcorr] [--full_xs]
"""
from pathlib import Path
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mars.master import MASTERModel
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--universe', default='csi300')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--tag', required=True)
p.add_argument('--relations', default='')
p.add_argument('--full_xs', action='store_true')
p.add_argument('--epochs', type=int, default=15)
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--data_dir', default='/data/dataset/MASTER')
p.add_argument('--relation_dir', default='/data/dataset/MASTER/MASTER_relations')
p.add_argument('--result_dir', default='results/r06_residuals')
p.add_argument('--ckpt_dir', default='/data/models/MARS/MARS_r6')
a = p.parse_args()

relations = [r for r in a.relations.split(',') if r]
need_ret = 'dcorr' in relations


def load(split):
    ds = pickle.load(open(f'{a.data_dir}/opensource/{a.universe}_dl_{split}.pkl', 'rb'))
    if relations:
        rel.attach(ds, a.relation_dir, a.universe, split, returns=need_ret)
    return ds


dl_train = load('train')
train = (dl_train, (None, '2017-12-22'))
EV = {'v2018': ('2018-01-01', '2018-12-31'), 'v2019': ('2019-01-01', '2019-12-31')}
print('Data loaded.', flush=True)
m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                beta=5 if a.universe == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
                n_epochs=a.epochs, lr=1e-5, GPU=a.gpu, seed=a.seed, train_stop_loss_thred=0.95,
                relations=relations, full_xs=a.full_xs)
t0 = time.time()
losses = []
for ep in range(a.epochs):
    tl = m.train_epoch(*train)
    losses.append(tl)
    print('epoch %d train_loss %.6f (%.0fs)' % (ep, tl, time.time() - t0), flush=True)
os.makedirs(a.ckpt_dir, exist_ok=True)
ck = f'{a.ckpt_dir}/{a.tag}_{a.universe}_{a.seed}_e{a.epochs - 1}.pkl'
torch.save(m.model.state_dict(), ck)
os.makedirs(a.result_dir, exist_ok=True)
name = f'{a.tag}_{a.universe}_{a.seed}'
out, meta = {}, {}
for k, (lo, hi) in EV.items():
    met, o = m.evaluate(dl_train, date_range=(lo, hi))
    out[k] = o['pred'].astype(np.float16)
    db = m.batches(dl_train, (lo, hi))
    ix = db.index()
    out[f'{k}_inst'] = np.asarray(ix.get_level_values('instrument')).astype('U12')
    out[f'{k}_dt'] = ix.get_level_values('datetime').values.astype('datetime64[D]')
    out[f'{k}_label'] = o['label_z']
    meta[k] = met
    print(k, {kk: round(v, 4) for kk, v in met.items()}, flush=True)
np.savez_compressed(f'{a.result_dir}/{name}_preds.npz', **out)
json.dump({'tag': a.tag, 'universe': a.universe, 'seed': a.seed, 'relations': relations, 'full_xs': a.full_xs,
           'epochs': a.epochs, 'losses': losses, 'metrics': meta, 'ckpt': ck, 'time': time.time() - t0,
           'n_params': sum(q.numel() for q in m.model.parameters())}, open(f'{a.result_dir}/{name}.json', 'w'), indent=1)
print('done', name, '%.0fs' % (time.time() - t0))
