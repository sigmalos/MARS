"""Paper trading, forward execution on a Qlib Exchange (one stateful account per model and universe).

Ledger: paper/forward/signals/<u>_<model>.csv is append-only (signal day, instrument, score). A signal day is
written once from the first data release that contains it and is never changed (sha256 per day kept in
signals_log.jsonl). The account (10,000,000 CNY, TopkDropout top-30, n_drop 3 / 5, close price, board limits,
costs 0.05% / 0.15% / min 5, 100-share lots) is re-simulated from the ledger on the newest release, i.e. trades on
day s+1 for the signal of day s. Daily account / holdings / orders are written to paper/forward/accounts/.

Start: first signal day = --first_signal (default 2026-11-11: the day after the replay window), first trade the
next trading day. Rolling models use their y<Y> checkpoint for signal days in year Y.

Daily routine (after the new chenditc release is extracted to /data/dataset/qlib_cn_chenditc/release_<YYYYMMDD>):
  python scripts/r08_paper/daily.py --release 20261203
which runs build_dataset.py -> check_dataset.py (if a previous build exists) -> predict.py -> forward.py.
Usage (this script only): python scripts/r08_paper/forward.py --release 20261202
"""
import argparse, hashlib, json, logging, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_lib as L

p = argparse.ArgumentParser()
p.add_argument('--release', required=True, help='YYYYMMDD of the chenditc release')
p.add_argument('--first_signal', default='2026-11-11')
p.add_argument('--models', default='S-MASTER,S-MARS,R-MASTER,R-MARS,R-DEC,OFFICIAL')
p.add_argument('--dir', default=L.PAPER_FORWARD)
a = p.parse_args()
rel_dir = f'{L.QLIB_RELEASES}/release_{a.release}/extracted/qlib_bin'
tag = f'{a.release[:4]}-{a.release[4:6]}-{a.release[6:]}'
os.makedirs(f'{a.dir}/signals', exist_ok=True)
os.makedirs(f'{a.dir}/accounts', exist_ok=True)
log_f = f'{a.dir}/signals_log.jsonl'

import qlib
from qlib.data import D
qlib.init(provider_uri=rel_dir, region='cn', logging_level=logging.ERROR)
cal = pd.DatetimeIndex(D.calendar(start_time=a.first_signal))
last = cal[-1]

summary = {'release': a.release, 'last_trading_day': str(last.date()), 'accounts': {}}
for u in ('csi300', 'csi800'):
    for name in a.models.split(','):
        if u not in L.MODELS[name]['universes']:
            continue
        pf = f'{L.PAPER_OUT}/predictions/fwd_{tag}_{u}_{name}.npz'
        if not os.path.exists(pf):
            raise FileNotFoundError(f'{pf}: run scripts/r08_paper/predict.py on release {a.release} first')
        z = np.load(pf)
        dt = z['datetime']
        S = np.stack([L.seed_signal(z['pred'][i], dt) for i in range(len(z['pred']))])
        sig = pd.DataFrame({'datetime': pd.DatetimeIndex(dt), 'instrument': z['instrument'].astype(str),
                            'score': L.deploy_signal(S, dt)})
        sig = sig[sig.datetime >= pd.Timestamp(a.first_signal)]
        led_f = f'{a.dir}/signals/{u}_{name}.csv'
        led = pd.read_csv(led_f, parse_dates=['datetime']) if os.path.exists(led_f) else sig.iloc[:0]
        known = set(led.datetime)
        new = sig[~sig.datetime.isin(known)]
        # overlap check: the newest release must reproduce the ledger on already recorded days (data revisions)
        ov = sig[sig.datetime.isin(known)].merge(led, on=['datetime', 'instrument'], how='outer', suffixes=('', '_led'))
        drift = float(np.nanmax(np.abs(ov.score - ov.score_led))) if len(ov) else 0.0
        miss = int(ov.score.isna().sum() + ov.score_led.isna().sum()) if len(ov) else 0
        if len(new):
            with open(log_f, 'a') as f:
                for d, g in new.groupby('datetime'):
                    h = hashlib.sha256(g[['instrument', 'score']].round(8).to_csv(index=False).encode()).hexdigest()
                    f.write(json.dumps({'universe': u, 'model': name, 'signal_day': str(d.date()), 'release': a.release,
                                        'n': len(g), 'sha256': h}) + '\n')
            led = pd.concat([led, new]).sort_values(['datetime', 'instrument'])
            led.to_csv(led_f + '.tmp', index=False, float_format='%.8f')
            os.replace(led_f + '.tmp', led_f)
        # re-simulate the account from the ledger: trade days = trading days after the first signal up to `last`
        days = sorted(set(led.datetime))
        trade_days = cal[(cal > days[0]) & (cal <= last)]
        acc = {'signal_days': len(days), 'first_signal': str(days[0].date()), 'last_signal': str(days[-1].date()),
               'new_signal_days': int(new.datetime.nunique()), 'ledger_vs_release_max_diff': drift, 'ledger_vs_release_missing': miss}
        if len(trade_days):
            score = led.set_index(['datetime', 'instrument'])['score']
            rep, pos, ind = L.run_backtest(score, u, str(trade_days[0].date()), str(trade_days[-1].date()))
            ex_net = rep['return'] - rep['cost'] - rep['bench']
            hold = []
            for d, ps in pos.items():
                for s, v in ps.position.items():
                    if isinstance(v, dict):
                        f_ = D.features([s], ['$factor'], d, d)
                        fac = float(f_.iloc[0, 0]) if len(f_) else np.nan
                        hold.append((d, s, int(round(v['amount'] * fac / 100.0)) * 100, v['price'] / fac, v['weight'], v.get('count_day')))  # lots; $factor is float32
            hold = pd.DataFrame(hold, columns=['datetime', 'instrument', 'shares', 'price', 'weight', 'days_held'])
            out = rep[['account', 'return', 'cost', 'bench', 'turnover', 'value', 'cash']].copy()
            out['excess_net'] = ex_net
            out['nav'] = out['account'] / L.ACCOUNT
            out['bench_nav'] = (1 + out['bench']).cumprod()
            out = out.join(ind[['ffr', 'deal_amount', 'count']])
            out.to_csv(f'{a.dir}/accounts/{u}_{name}_daily.csv', float_format='%.6f')
            hold.to_csv(f'{a.dir}/accounts/{u}_{name}_holdings.csv', index=False, float_format='%.4f')
            # target list for the next trading day: what TopkDropout would hold after trading on the latest signal
            top = led[led.datetime == days[-1]].nlargest(L.TOPK, 'score')
            top.to_csv(f'{a.dir}/accounts/{u}_{name}_top30_{days[-1].date()}.csv', index=False, float_format='%.6f')
            acc.update({'trade_days': len(rep), 'first_trade': str(rep.index[0].date()), 'last_trade': str(rep.index[-1].date()),
                        'account': float(rep['account'].iloc[-1]), 'nav': float(out['nav'].iloc[-1]),
                        'bench_nav': float(out['bench_nav'].iloc[-1]), 'cum_excess_net': float(ex_net.sum()),
                        'cost_total': float(rep['total_cost'].iloc[-1]),
                        'turnover_mean': float(rep['turnover'].mean()), 'ffr_mean': float(ind['ffr'].mean()),
                        'holdings': int(len(hold[hold.datetime == hold.datetime.max()])) if len(hold) else 0})
        summary['accounts'][f'{u}/{name}'] = acc
        print(u, name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in acc.items()}), flush=True)
json.dump(summary, open(f'{a.dir}/state_{a.release}.json', 'w'), indent=1)
json.dump(summary, open(f'{a.dir}/state_latest.json', 'w'), indent=1)
