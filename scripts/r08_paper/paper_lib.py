"""Shared definitions for the paper-trading scripts: frozen model registry, signal construction,
board-aware Qlib exchange. Helper module, not a script. See docs/experiments/08-模拟盘回放与前向执行.md.
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd

ROOT = str(Path(__file__).resolve().parents[2])
QLIB_RELEASES = '/data/dataset/qlib_cn_chenditc'          # release_<YYYYMMDD>/extracted/qlib_bin
PAPER_DATA = '/data/dataset/MARS/MARS_paper'                 # <release>/ forward builds
RESULTS = os.path.join(ROOT, 'results')
PAPER_OUT = os.path.join(RESULTS, 'r08_paper')            # predictions and historical replay
PAPER_FORWARD = os.path.join(ROOT, 'paper', 'forward')  # persistent ledger, accounts and release state
R4_CKPT = '/data/models/MARS/MARS_r4_ckpt'
R7_CKPT = '/data/models/MARS/MARS_r7'
R8_CKPT = '/data/models/MARS/MARS_r8'
EPOCHS = list(range(6, 15))                           # fixed rule of round 4: z-score ensemble of epochs 6..14
BENCH = {'csi300': 'SH000300', 'csi800': 'SH000906'}
N_DROP = {'csi300': 3, 'csi800': 5}                   # README: turnover-constrained TopkDropout
TOPK = 30
ACCOUNT = 10_000_000

# name -> spec. 'ckpt' is formatted with universe / seed / epoch / year; 'out' = model output key.
MODELS = {
    'S-MASTER': dict(relations=[], graph_mode='joint', seeds=range(10), universes=('csi300', 'csi800'),
                     ckpt=R4_CKPT + '/base/base_{u}_full_{s}_e{e}.pkl', out='pred'),
    'S-MARS': dict(relations=['ind', 'dcorr'], graph_mode='joint', seeds=range(10), universes=('csi300', 'csi800'),
                   ckpt=R4_CKPT + '/ic/ic_{u}_full_{s}_e{e}.pkl', out='pred'),
    'R-MASTER': dict(relations=['ind', 'dcorr'], graph_mode='dec', seeds=range(3), universes=('csi300',), rolling=True,
                     ckpt='{root}/dec_{u}_y{y}_{s}_e{e}.pkl', out='pred_master'),
    'R-MARS': dict(relations=['ind', 'dcorr'], graph_mode='joint', seeds=range(3), universes=('csi300',), rolling=True,
                   ckpt='{root}/b1_{u}_y{y}_{s}_e{e}.pkl', out='pred'),
    'R-DEC': dict(relations=['ind', 'dcorr'], graph_mode='dec', seeds=range(3), universes=('csi300',), rolling=True,
                  ckpt='{root}/dec_{u}_y{y}_{s}_e{e}.pkl', out='pred'),
    'OFFICIAL': dict(relations=[], graph_mode='joint', seeds=(0,), universes=('csi300', 'csi800'), epochs=[None],
                     ckpt=ROOT + '/model/{u}_opensource_{s}.pkl', out='pred'),
}
PRIMARY = [('S-MARS', 'S-MASTER', 'csi300'), ('S-MARS', 'S-MASTER', 'csi800'), ('R-MARS', 'R-MASTER', 'csi300')]
RETRAIN = {'S-MASTER': ('base', 'pred'), 'S-MARS': ('ic', 'pred'), 'R-MASTER': ('dec', 'pred_master'),
           'R-MARS': ('b1', 'pred'), 'R-DEC': ('dec', 'pred')}


def ckpt_path(name, u, s, e, year=None):
    m = MODELS[name]
    root = R7_CKPT if (year is not None and year <= 2024) else R8_CKPT
    return m['ckpt'].format(u=u, s=s, e=e, y=year, root=root)


def rolling_year(day):
    """Model year used on a signal day under annual retraining (the y<Y> model is trained up to late Y-1)."""
    return pd.Timestamp(day).year


def build_model(name, u, seed, gpu=0):
    import sys
    sys.path.insert(0, ROOT)
    from mars.master import MASTERModel
    m = MODELS[name]
    return MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                       beta=5 if u == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
                       n_epochs=1, lr=1e-5, GPU=gpu, seed=seed, train_stop_loss_thred=0.95,
                       relations=m['relations'], graph_mode=m['graph_mode'])


def zscore_days(P, dt):
    """P [..., n] raw scores, dt [n] sorted dates -> cross-sectional z-scores per day (population std, as in scripts/r07_rolling/evaluate.py)."""
    P = np.asarray(P, np.float64)
    Z = np.empty_like(P)
    _, st = np.unique(dt, return_index=True)
    for s, e in zip(st, list(st[1:]) + [len(dt)]):
        X = P[..., s:e]
        Z[..., s:e] = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-12)
    return Z


def seed_signal(P_epochs, dt):
    """[E, n] epoch predictions -> per-seed signal (mean of daily z-scores over epochs)."""
    return zscore_days(P_epochs, dt).mean(0)


def deploy_signal(S_seeds, dt):
    """[n_seeds, n] per-seed signals -> deployable signal (mean of daily z-scores over seeds)."""
    return zscore_days(S_seeds, dt).mean(0)


def to_series(values, inst, dt):
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(dt), pd.Index(np.asarray(inst).astype(str))],
                                    names=['datetime', 'instrument'])
    return pd.Series(np.asarray(values, np.float64), index=idx).sort_index()


def make_exchange(codes, start, end, deal_price='close'):
    """Qlib Exchange with board-specific price limits: |$change| >= 9.5% blocks buying (up) / selling (down);
    ChiNext (SZ300/SZ301, from 2020-08-24) and STAR (SH688/SH689): 19.5%. Suspended (no close) = not tradable.
    Costs: buy 0.05%, sell 0.15%, min 5 CNY; trade unit 100 shares (uses $factor)."""
    from qlib.backtest.exchange import Exchange

    class BoardExchange(Exchange):
        def _update_limit(self, limit_threshold):
            q = self.quote_df
            suspended = q['$close'].isna()
            inst = q.index.get_level_values('instrument').astype(str)
            dt = q.index.get_level_values('datetime')
            wide = inst.str.startswith(('SH688', 'SH689')) | (inst.str.startswith(('SZ300', 'SZ301')) &
                                                                (dt >= pd.Timestamp('2020-08-24')))
            thr = np.where(wide, 0.195, 0.095)
            ch = q['$change'].values
            q['limit_buy'] = (ch >= thr) | suspended.values
            q['limit_sell'] = (ch <= -thr) | suspended.values

    return BoardExchange(freq='day', start_time=start, end_time=end, codes=sorted(set(codes)), deal_price=deal_price,
                         limit_threshold=0.095, open_cost=0.0005, close_cost=0.0015, min_cost=5.0, trade_unit=100)


def run_backtest(score, universe, start, end, n_drop=None, deal_price='close', account=ACCOUNT, exec_points=1):
    """TopkDropout (topk 30, n_drop) on a board-aware Exchange; score = Series (datetime, instrument).
    Returns (daily report DataFrame with 'return'/'cost'/'bench', positions dict, indicators DataFrame).
    `return` is gross, `account` is net of costs. exec_points > 1 spans the order over several days."""
    from qlib.backtest import backtest
    from qlib.backtest.executor import SimulatorExecutor
    from qlib.contrib.strategy import TopkDropoutStrategy
    n_drop = N_DROP[universe] if n_drop is None else n_drop
    strategy = TopkDropoutStrategy(signal=score.sort_index(), topk=TOPK, n_drop=n_drop)
    ex = make_exchange(score.index.get_level_values('instrument'), start, end, deal_price=deal_price)
    pmd, ind = backtest(start_time=start, end_time=end, strategy=strategy, account=account, benchmark=BENCH[universe],
                        exchange_kwargs={'exchange': ex, 'freq': 'day'},
                        executor=SimulatorExecutor(time_per_step='day', generate_portfolio_metrics=True))
    return pmd['1day'][0], pmd['1day'][1], ind['1day'][0]


def risk(r, n=252):
    r = pd.Series(r).dropna()
    cs = r.cumsum()
    return {'AR': float(r.mean() * n), 'vol': float(r.std() * np.sqrt(n)),
            'IR': float(r.mean() / r.std() * np.sqrt(n)), 'MDD': float((cs - cs.cummax()).min())}
