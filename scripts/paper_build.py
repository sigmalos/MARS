"""Paper trading, step 1: build the forward dataset (features + relations) from one chenditc qlib_bin release.

Same features as scripts/build_oos.py (Alpha158 + 63 market features of data/csi_market_information.csv, label
Ref($close,-5)/Ref($close,-1)-1, TSDataSampler step_len 8, fillna ffill+bfill) but the RobustZScoreNorm statistics
are *not* refitted: the stored 2008-01..2020-03 statistics of the 2023+ rebuild (<norm_dir>/<uni>_norm_stats.npz)
are applied, so only a short history has to be loaded every day. Samples run up to the last trading day of the
release (the last 5 days have NaN labels: they are the days the paper accounts trade on).

Relations (as scripts/build_oos_relations.py): point-in-time CSRC industry (latest baostock record effective on or
before the sample date, vocabulary of the 2023+ rebuild, new labels appended), corr10 / hv20, and the return matrix
+ per-sample indices for the on-the-fly correlation graph (returns strictly before t).

Outputs <out>/<uni>_dl_test.pkl, <uni>_test.npz, <uni>_test_idx.npz, returns.npz, vocab.json, build.json
Usage: python scripts/paper_build.py --qlib_dir <release>/extracted/qlib_bin --out /data/dataset/MARS_paper/2026-12-02
"""
import argparse
import bisect
import glob
import hashlib
import json
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--qlib_dir', required=True)
p.add_argument('--out', required=True)
p.add_argument('--universes', default='csi300,csi800')
p.add_argument('--start', default='2026-09-01', help='first sample day (keep an overlap with the 2023+ rebuild for checks)')
p.add_argument('--load_start', default='2025-09-01', help='history loaded for rolling features / returns')
p.add_argument('--norm_dir', default='/data/dataset/MASTER_oos/opensource')
p.add_argument('--market_csv', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data',
                                                    'csi_market_information.csv'))
p.add_argument('--csrc_raw', default='/data/dataset/MASTER_relations/csrc_pit_raw_*.csv,'
                                     '/data/dataset/MASTER_oos_relations/csrc_pit_raw_*.csv')
p.add_argument('--vocab', default='/data/dataset/MASTER_oos_relations/csrc_backfill_20261130/vocab.json')
p.add_argument('--step_len', type=int, default=8)
p.add_argument('--kernels', type=int, default=8)
a = p.parse_args()

import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D
from qlib.data.dataset import TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP

qlib.init(provider_uri=a.qlib_dir, region='cn', kernels=a.kernels, logging_level=logging.WARNING)
os.makedirs(a.out, exist_ok=True)
cal_all = pd.DatetimeIndex(D.calendar(start_time=a.load_start))
last_day = cal_all[-1]
a_fields, a_names = Alpha158DL.get_feature_config()
mk_fields = list(pd.read_csv(a.market_csv, header=[0, 1], nrows=0).columns.get_level_values(1)[1:])
fields, names = a_fields + mk_fields, a_names + mk_fields
assert len(fields) == 221
t0 = time.time()
info = {'qlib_dir': a.qlib_dir, 'last_day': str(last_day.date()), 'start': a.start, 'universes': {}}


def build_dataset(uni):
    st = np.load(f'{a.norm_dir}/{uni}_norm_stats.npz', allow_pickle=True)
    assert list(st['columns']) == names, 'feature order differs from the stored normalisation statistics'
    handler = DataHandlerLP(
        instruments=uni, start_time=a.load_start, end_time=str(last_day.date()),
        data_loader={'class': 'QlibDataLoader', 'kwargs': {'config': {
            'feature': (fields, names), 'label': (['Ref($close, -5) / Ref($close, -1) - 1'], ['LABEL0'])}, 'freq': 'day'}},
        infer_processors=[], learn_processors=[], process_type=DataHandlerLP.PTYPE_A)
    df = handler.fetch(col_set=['feature', 'label'], data_key=DataHandlerLP.DK_I)
    # RobustZScoreNorm.__call__ (clip_outlier) with the stored statistics, then Fillna(0) on the features
    X = df['feature']
    X = X - st['median']
    X = X / st['std']
    X = np.clip(X, -3, 3).fillna(0)
    df[[('feature', c) for c in names]] = X.values
    cal = sorted(df.index.get_level_values('datetime').unique())
    lo = bisect.bisect_left(cal, pd.Timestamp(a.start))
    assert lo >= 120, 'load_start too late: need >= 120 trading days of history before --start'
    pad = cal[lo - a.step_len]
    data = df.loc[pad:last_day].sort_index()
    # TSDataSampler in the layout of the official pickles (see build_oos.py: <datetime, instrument> order)
    ds = TSDataSampler.__new__(TSDataSampler)
    ds.start, ds.end = pd.Timestamp(a.start).date(), last_day.date()
    ds.step_len, ds.fillna_type = a.step_len, 'ffill+bfill'
    ds.data_arr = np.append(data.values.astype(np.float32), np.full((1, data.shape[1]), np.nan, np.float32), axis=0)
    ds.nan_idx = len(ds.data_arr) - 1
    pos = pd.Series(np.arange(len(data)), index=data.index, dtype=object).unstack().sort_index().sort_index(axis=1)
    ds.idx_df = pos
    row_of = {d: i for i, d in enumerate(pos.index)}
    col_of = {s: i for i, s in enumerate(pos.columns)}
    dts, insts = data.index.get_level_values('datetime'), data.index.get_level_values('instrument')
    idx_map = np.array([(row_of[d], col_of[s]) for d, s in zip(dts, insts)], dtype=np.int32)
    keep = np.asarray(dts >= cal[lo])
    ds.idx_map, ds.data_index = idx_map[keep], data.index[keep]
    ds.start_idx = np.int64(0)
    ds.end_idx = np.int64(len(ds.idx_map))
    ds.idx_arr = np.array(pos.values, dtype=np.float64)
    fn = f'{a.out}/{uni}_dl_test.pkl'
    with open(fn + '.tmp', 'wb') as f:
        pickle.dump(ds, f, protocol=4)
    os.replace(fn + '.tmp', fn)
    ix = ds.get_index()
    days = ix.get_level_values('datetime').unique()
    print(f'{uni}: samples {len(ds)} days {len(days)} {days.min().date()}..{days.max().date()} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return ds


# ------------------------------------------------------------------ relations
csrc = pd.concat([pd.read_csv(f, dtype=str) for pat in a.csrc_raw.split(',') for f in sorted(glob.glob(pat))],
                 ignore_index=True)
if 'query_date' in csrc.columns:   # never use a record that was not yet published at the snapshot date
    q = pd.to_datetime(csrc['query_date'], errors='coerce')
    assert not (pd.to_datetime(csrc['updateDate']) > q).fillna(False).any(), 'future-dated CSRC record'
csrc = csrc[csrc['industry'].fillna('') != ''].drop_duplicates(['instrument', 'updateDate'])
rec = {s: (g['updateDate'].values.astype('datetime64[D]'), g['industry'].values)
       for s, g in csrc.sort_values('updateDate').groupby('instrument')}
vocab = json.load(open(a.vocab))
n_vocab0 = len(vocab['csrc'])

datasets = {u: build_dataset(u) for u in a.universes.split(',')}
idx_of = {u: ds.get_index() for u, ds in datasets.items()}
all_inst = sorted(set().union(*[set(ix.get_level_values('instrument')) for ix in idx_of.values()]))
cal = pd.DatetimeIndex(D.calendar(start_time=a.load_start, end_time=str(last_day.date())))
px = D.features(all_inst, ['$close'], start_time=a.load_start, end_time=str(last_day.date()))['$close']
px = px.unstack('instrument').reindex(index=cal, columns=all_inst)
ret = (px / px.shift(1) - 1).values.astype(np.float32)
cal_d = cal.values.astype('datetime64[D]')
np.savez(f'{a.out}/returns.npz', ret=ret, cal=cal_d, instrument=np.array(all_inst, dtype='U12'))
cal_pos = {d: i for i, d in enumerate(cal_d)}
col_of = {s: i for i, s in enumerate(all_inst)}
rand_key = dict(zip(all_inst, np.random.RandomState(123).permutation(len(all_inst))))
for u, ix in idx_of.items():
    inst = np.asarray(ix.get_level_values('instrument')).astype('U12')
    dt = ix.get_level_values('datetime').values.astype('datetime64[D]')
    n = len(inst)
    ids = np.full(n, -1, np.int32)
    age = np.full(n, -1, np.int64)
    for s in np.unique(inst):
        r = np.where(inst == s)[0]
        if s not in rec:
            continue
        eff, lab = rec[s]
        pp = np.searchsorted(eff, dt[r], side='right') - 1
        ok = pp >= 0
        for i, qq in zip(r[ok], pp[ok]):
            ids[i] = vocab['csrc'].setdefault(lab[qq], len(vocab['csrc']))
        age[r[ok]] = (dt[r[ok]] - eff[pp[ok]]).astype(np.int64)
    days, starts = np.unique(dt, return_index=True)
    bnd = list(starts) + [n]
    rnd = np.empty(n, np.int32)
    corr10 = np.full((n, 10), -1, np.int16)
    hv20 = np.full(n, np.nan, np.float32)
    cal_idx = np.array([cal_pos[d] for d in dt], np.int32)
    inst_idx = np.array([col_of[s] for s in inst], np.int32)
    assert cal_idx.min() >= 60
    for j in range(len(days)):
        lo, hi = bnd[j], bnd[j + 1]
        keys = np.array([rand_key[x] for x in inst[lo:hi]])
        seg = np.empty(hi - lo, np.int32)
        seg[np.argsort(keys, kind='stable')] = np.sort(ids[lo:hi])
        rnd[lo:hi] = seg
        t, cols = cal_idx[lo], inst_idx[lo:hi]
        H = ret[t - 19:t + 1, cols].astype(np.float64)
        hv20[lo:hi] = np.where((~np.isnan(H)).sum(0) >= 10, np.nanstd(H, axis=0, ddof=1), np.nan)
        W = ret[t - 60:t, cols].astype(np.float64)
        m = ~np.isnan(W)
        cnt = m.sum(0)
        mean = np.where(m, W, 0).sum(0) / np.maximum(cnt, 1)
        Xc = np.where(m, W - mean, 0.0)
        sd = np.sqrt((Xc ** 2).sum(0) / np.maximum(cnt - 1, 1))
        valid = (cnt >= 40) & (sd > 0)
        Z = np.where(valid, Xc / np.where(sd > 0, sd, 1), 0.0)
        C = Z.T @ Z / 59
        C[:, ~valid] = -np.inf
        np.fill_diagonal(C, -np.inf)
        kk = min(10, max(int(valid.sum()) - 1, 0))
        if kk > 0:
            top = np.argpartition(-C, kk - 1, axis=1)[:, :kk]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(C, top, 1), axis=1), 1)
            top[~valid] = -1
            corr10[lo:hi, :kk] = top
    np.savez_compressed(f'{a.out}/{u}_test.npz', instrument=inst, datetime=dt, csrc=ids, csrc_rand=rnd, corr10=corr10, hv20=hv20)
    np.savez_compressed(f'{a.out}/{u}_test_idx.npz', instrument=inst, datetime=dt, cal_idx=cal_idx, inst_idx=inst_idx)
    info['universes'][u] = {'samples': int(n), 'days': int(len(days)), 'first': str(days[0]), 'last': str(days[-1]),
                            'csrc_coverage': float((ids >= 0).mean()),
                            'csrc_max_age_days': int(age.max()), 'hv20_valid': float(np.isfinite(hv20).mean())}
    print(u, json.dumps(info['universes'][u]), flush=True)
json.dump(vocab, open(f'{a.out}/vocab.json', 'w'), ensure_ascii=False)
info['new_csrc_labels'] = len(vocab['csrc']) - n_vocab0
info['csrc_last_effective'] = str(csrc.updateDate.max())
info['files'] = {os.path.basename(f): hashlib.sha256(open(f, 'rb').read()).hexdigest()
                 for f in sorted(glob.glob(f'{a.out}/*.npz')) + sorted(glob.glob(f'{a.out}/*.pkl'))}
json.dump(info, open(f'{a.out}/build.json', 'w'), indent=1)
print('DONE %.0fs' % (time.time() - t0), flush=True)
