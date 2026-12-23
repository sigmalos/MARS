"""Round-6: score an existing fold-3 checkpoint on 2018 / 2019 in the train_fold.py output format (used for the
Base-1 'official' arm, which reuses the round-4 'ic' fold-3 epoch-15 checkpoints, file suffix _e14.pkl).
Also checks the 2018 predictions against the archived round-4 float16 predictions.
Usage: python scripts/r06_residuals/score_checkpoint.py --tag ic_official --seed 0 --relations ind,dcorr --ckpt <path> [--ref <preds.npz>]
"""
from pathlib import Path
import argparse, json, os, pickle, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mars.master import MASTERModel
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--universe', default='csi300')
p.add_argument('--relations', default='')
p.add_argument('--ckpt', required=True)
p.add_argument('--ref', default='')
p.add_argument('--result_dir', default='results/r06_residuals')
p.add_argument('--data_dir', default='/data/dataset/MASTER')
p.add_argument('--relation_dir', default='/data/dataset/MASTER/MASTER_relations')
a = p.parse_args()
relations = [r for r in a.relations.split(',') if r]
ds = pickle.load(open(f'{a.data_dir}/opensource/{a.universe}_dl_train.pkl', 'rb'))
if relations:
    rel.attach(ds, a.relation_dir, a.universe, 'train', returns='dcorr' in relations)
m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                beta=5 if a.universe == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
                n_epochs=1, lr=1e-5, GPU=0, seed=a.seed, relations=relations)
m.load_param(a.ckpt)
out, meta = {}, {}
for k, (lo, hi) in {'v2018': ('2018-01-01', '2018-12-31'), 'v2019': ('2019-01-01', '2019-12-31')}.items():
    met, o = m.evaluate(ds, date_range=(lo, hi))
    ix = m.batches(ds, (lo, hi)).index()
    out[k] = o['pred'].astype(np.float16)
    out[f'{k}_inst'] = np.asarray(ix.get_level_values('instrument')).astype('U12')
    out[f'{k}_dt'] = ix.get_level_values('datetime').values.astype('datetime64[D]')
    out[f'{k}_label'] = o['label_z']
    meta[k] = met
    if k == 'v2018' and a.ref:
        ref = np.load(a.ref)['v2018'][14].astype(np.float32)
        meta['check_v2018_max_abs_diff_vs_r4'] = float(np.abs(o['pred'] - ref).max())
    print(k, {kk: round(v, 4) for kk, v in met.items()}, flush=True)
os.makedirs(a.result_dir, exist_ok=True)
name = f'{a.tag}_{a.universe}_{a.seed}'
np.savez_compressed(f'{a.result_dir}/{name}_preds.npz', **out)
json.dump({'tag': a.tag, 'universe': a.universe, 'seed': a.seed, 'relations': relations, 'full_xs': False,
           'ckpt': a.ckpt, 'metrics': meta, 'reused': True}, open(f'{a.result_dir}/{name}.json', 'w'), indent=1)
print('done', name, meta.get('check_v2018_max_abs_diff_vs_r4'))
