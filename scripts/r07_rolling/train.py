"""Round 7 runner: stop-gradient / decoupled graph branch, rolling retraining, post-2020 validation.

One training timeline 2008-01-02 .. 2026-11-10 is formed from four non-overlapping segments with the same features
(Alpha158 + 63 market features, RobustZScoreNorm fitted on 2008-01..2020-03):
  train  official csi*_dl_train   ..2020-03-31          relations /data/dataset/MASTER/MASTER_relations
  valid  official csi*_dl_valid   2020-04-01..2020-06-30   (same)
  test   official csi*_dl_test    2020-07-01..2022-12-31   (same)
  oos    rebuilt 2023+ test       2023-01-01..             relations csrc_backfill_20261130 (complete industry)
Each dataset keeps its own return matrix for the on-the-fly correlation graph (see MASTERModel.day_corr).

--mode static : train on the official training file only (= round-4 'full' runs); evaluate test and oos.
--mode roll --year Y : train on every day up to 6 trading days before the first trading day of Y (labels use
                       close_{t+5}: purge gap), evaluate year Y.
By default a run trains exactly --epochs epochs and evaluates --eval_epochs. With --stop_loss, each prediction head
is evaluated and saved on its first training MSE at or below the threshold. Use --epochs 0 to run until convergence.
Evaluation never extends beyond --eval_until (screening: 2024-12-31, the final-test period
2025-01-02.. stays untouched until the configuration is frozen).
Outputs (result_dir): <name>.json, <name>_preds.npz (float16 [n_eval_epochs, n] per set; 'dec' also <set>_master),
index_<universe>_<set>.npz (instrument, datetime, label_z, label_raw). Checkpoints of the evaluated epochs: ckpt_dir.
"""
from pathlib import Path
import argparse, json, os, pickle, sys, time
from itertools import count
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mars.master import MASTERModel
from mars import relations as rel

p = argparse.ArgumentParser()
p.add_argument('--universe', default='csi300', choices=['csi300', 'csi800'])
p.add_argument('--seed', type=int, default=0)
p.add_argument('--tag', required=True)
p.add_argument('--relations', default='')
p.add_argument('--graph_mode', default='joint', choices=['joint', 'sg', 'dec'])
p.add_argument('--mode', default='roll', choices=['static', 'roll'])
p.add_argument('--year', type=int, default=0)
p.add_argument('--epochs', type=int, default=15)
p.add_argument('--eval_epochs', default='6-14')
p.add_argument('--stop_loss', type=float, help='save each head at its first epoch with train MSE <= this value')
p.add_argument('--eval_until', default='2024-12-31')
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--require_cuda', action='store_true', help='fail before loading data if CUDA is unavailable')
p.add_argument('--official_dir', default='/data/dataset/MASTER')
p.add_argument('--official_rel', default='/data/dataset/MASTER/MASTER_relations')
p.add_argument('--oos_dir', default='/data/dataset/MASTER/MASTER_oos')
p.add_argument('--oos_rel', default='/data/dataset/MASTER/MASTER_oos_relations/csrc_backfill_20261130')
p.add_argument('--result_dir', default='results/r07_rolling')
p.add_argument('--ckpt_dir', default='/data/models/MARS/MARS_r7')
p.add_argument('--max_train_days', type=int, default=0, help='debug: keep only the last n training days')
a = p.parse_args()
if a.require_cuda and not torch.cuda.is_available():
    p.error('CUDA is unavailable')
if a.epochs < 0 or (a.epochs == 0 and a.stop_loss is None):
    p.error('--epochs must be positive unless --stop_loss is enabled')
if a.stop_loss is not None and (not np.isfinite(a.stop_loss) or a.stop_loss <= 0):
    p.error('--stop_loss must be positive and finite')

relations = [r for r in a.relations.split(',') if r]
need_ret = 'dcorr' in relations
lo_e, hi_e = (int(v) for v in a.eval_epochs.split('-'))
EVAL_EPOCHS = list(range(lo_e, hi_e + 1))
UNTIL = pd.Timestamp(a.eval_until)
SEG = {'train': (None, '2020-03-31'), 'valid': ('2020-04-01', '2020-06-30'),
       'test': ('2020-07-01', '2022-12-31'), 'oos': ('2023-01-01', None)}


def load(name):
    if name == 'oos':
        f, rdir, split = f'{a.oos_dir}/opensource/{a.universe}_dl_test.pkl', a.oos_rel, 'test'
    else:
        f, rdir, split = f'{a.official_dir}/opensource/{a.universe}_dl_{name}.pkl', a.official_rel, name
    ds = pickle.load(open(f, 'rb'))
    if relations:
        rel.attach(ds, rdir, a.universe, split, returns=need_ret)
    return ds


def days_of(ds, rng):
    d = pd.DatetimeIndex(ds.get_index().get_level_values('datetime').unique()).sort_values()
    lo, hi = rng
    if lo is not None:
        d = d[d >= pd.Timestamp(lo)]
    if hi is not None:
        d = d[d <= pd.Timestamp(hi)]
    return d


def clip(rng, lo=None, hi=None):
    """intersection of the segment range with [lo, hi]; None if empty."""
    l0, h0 = (pd.Timestamp(v) if v else None for v in rng)
    l = max([v for v in (l0, lo) if v is not None], default=None)
    h = min([v for v in (h0, hi) if v is not None], default=None)
    if l is not None and h is not None and l > h:
        return None
    return (str(l.date()) if l is not None else None, str(h.date()) if h is not None else None)


t_load = time.time()
need = ['train'] if a.mode == 'static' else [n for n in SEG if a.year > {'train': 0, 'valid': 2020, 'test': 2020, 'oos': 2023}[n]]
if a.mode == 'static':
    need += ['test', 'oos']
else:
    need = sorted(set(need) | {'oos' if a.year >= 2023 else 'test'}, key=list(SEG).index)
DS = {n: load(n) for n in need}
cal = pd.DatetimeIndex(sorted(set().union(*[set(days_of(DS[n], SEG[n])) for n in DS])))

if a.mode == 'static':
    train = [(DS['train'], None)]
    evals = {'test': (DS['test'], SEG['test']), 'oos': (DS['oos'], clip(SEG['oos'], hi=UNTIL))}
else:
    first = int(np.searchsorted(cal, pd.Timestamp(f'{a.year}-01-01')))
    cutoff = cal[first - 6]
    train = [(DS[n], clip(SEG[n], hi=cutoff)) for n in DS if clip(SEG[n], hi=cutoff) is not None
             and len(days_of(DS[n], clip(SEG[n], hi=cutoff)))]
    ev_set = 'oos' if a.year >= 2023 else 'test'
    hi = min(pd.Timestamp(f'{a.year}-12-31'), UNTIL)
    evals = {f'y{a.year}': (DS[ev_set], clip(SEG[ev_set], lo=cal[first], hi=hi))}
for name, (ds, rng) in evals.items():
    assert rng is not None and days_of(ds, rng).max() <= UNTIL, f'evaluation beyond {UNTIL.date()}: {name} {rng}'
if a.max_train_days:
    keep_from = days_of(train[-1][0], train[-1][1])[-a.max_train_days]
    train = [(train[-1][0], (str(keep_from.date()), train[-1][1][1] if train[-1][1] else None))]
n_train_days = sum(len(days_of(ds, rng if rng else (None, None))) for ds, rng in train)
print(f'Data loaded ({time.time() - t_load:.0f}s). train segments:',
      [(rng if rng else 'all') for _, rng in train], 'days', n_train_days, '| eval', {k: v[1] for k, v in evals.items()}, flush=True)

m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                beta=5 if a.universe == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
                n_epochs=a.epochs, lr=1e-5, GPU=a.gpu, seed=a.seed, train_stop_loss_thred=0.95,
                relations=relations, graph_mode=a.graph_mode)
name = f'{a.tag}_{a.universe}_' + ('static' if a.mode == 'static' else f'y{a.year}') + f'_{a.seed}'
os.makedirs(a.result_dir, exist_ok=True)
os.makedirs(a.ckpt_dir, exist_ok=True)
t0 = time.time()
hist, preds = [], {}
is_dec = bool(relations) and a.graph_mode == 'dec'
heads = ('pred', 'pred_master') if is_dec else ('pred',)
stop_epochs = {}
track_graph = is_dec and a.stop_loss is not None
epoch_numbers = range(a.epochs) if a.epochs else count()
for ep in epoch_numbers:
    loss = m.train_epoch_multi(train, monitor_graph_mse=track_graph)
    tl, graph_mse = loss if track_graph else (loss, None)
    rec = {'epoch': ep, 'train_loss': tl, 'time': time.time() - t0}
    if a.stop_loss is None:
        selected = heads if ep in EVAL_EPOCHS else ()
    else:
        head_mse = {'pred': tl}
        if track_graph:
            rec['train_loss_graph'] = graph_mse
            head_mse = {'pred': graph_mse, 'pred_master': tl}
        if not all(np.isfinite(mse) for mse in head_mse.values()):
            raise RuntimeError(f'non-finite training MSE at epoch {ep}: {head_mse}')
        selected = tuple(head for head in heads if head not in stop_epochs and head_mse[head] <= a.stop_loss)
        stop_epochs.update(dict.fromkeys(selected, ep))
    if selected:
        torch.save(m.model.state_dict(), f'{a.ckpt_dir}/{name}_e{ep}.pkl')
        for es, (ds, rng) in evals.items():
            met, o = m.evaluate(ds, date_range=rng)
            if 'pred' in selected:
                rec.update({f'{es}_{k}': v for k, v in met.items()})
            for head in selected:
                key = es if head == 'pred' else f'{es}_master'
                preds.setdefault(key, []).append(o[head].astype(np.float16))
            f = os.path.join(a.result_dir, f'index_{a.universe}_{es}.npz')
            if not os.path.exists(f):
                db = m.batches(ds, rng)
                ix = db.index()
                lab = np.concatenate([db.get(k)[0][:, -1, -1].numpy() for k in range(len(db))])
                tmp = f'{f[:-4]}.{os.getpid()}.tmp.npz'
                np.savez_compressed(tmp, instrument=np.asarray(ix.get_level_values('instrument')).astype('U12'),
                                    datetime=ix.get_level_values('datetime').values.astype('datetime64[D]'),
                                    label_z=o['label_z'], label_raw=lab.astype(np.float32))
                os.replace(tmp, f)
    hist.append(rec)
    print('epoch %d train_loss %.6f %s (%.0fs)' % (ep, tl, ' '.join(
        f'{es} ric {rec[es + "_RIC"]:.4f}' for es in evals if es + '_RIC' in rec), rec['time']), flush=True)
    if a.stop_loss is not None and len(stop_epochs) == len(heads):
        break
result = {'tag': a.tag, 'universe': a.universe, 'seed': a.seed, 'mode': a.mode, 'year': a.year,
          'relations': relations, 'graph_mode': a.graph_mode, 'epochs': len(hist), 'eval_epochs': EVAL_EPOCHS,
          'train_segments': [rng for _, rng in train], 'train_days': n_train_days,
          'evals': {k: v[1] for k, v in evals.items()}, 'history': hist, 'time': time.time() - t0,
          'n_params': sum(q.numel() for q in m.model.parameters())}
if a.stop_loss is not None:
    result.update(stop_loss=a.stop_loss, stop_epochs=stop_epochs, max_epochs=a.epochs or None,
                  eval_epochs=sorted(set(stop_epochs.values())))
    if len(stop_epochs) != len(heads):
        missing = sorted(set(heads) - stop_epochs.keys())
        diagnostic = os.path.join(a.result_dir, f'{name}_unreached.json')
        with open(diagnostic, 'w') as f:
            json.dump(result, f, indent=1, default=float)
        raise RuntimeError(f'{name}: MSE threshold not reached for {missing} in {a.epochs} epochs. See {diagnostic}')
np.savez_compressed(os.path.join(a.result_dir, f'{name}_preds.npz'), **{k: np.stack(v) for k, v in preds.items()})
result_path = os.path.join(a.result_dir, f'{name}.json')
with open(f'{result_path}.tmp', 'w') as f:
    json.dump(result, f, indent=1, default=float)
os.replace(f'{result_path}.tmp', result_path)
print('done', name, '%.0fs' % (time.time() - t0), flush=True)
