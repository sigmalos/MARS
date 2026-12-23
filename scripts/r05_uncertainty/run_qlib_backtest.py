"""Round-5 step 5: Qlib backtest_daily (close price, default costs buy 0.05% / sell 0.15%, min 5 CNY, limit /
suspension checks) of the frozen strategies, to confirm the vectorised results. Score = per-day z-scored
mu or alpha; swap rule as mars/swap.qlib_swap_backtest (gate mode, kappa = 0) with margin tau and a per-day
swap cap (0 on gated days).
Usage: python scripts/r05_uncertainty/run_qlib_backtest.py results/r05_uncertainty/selected_rules.json results/r05_uncertainty/qlib_backtest.json [strategies]
"""
from pathlib import Path
import copy, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import forecasts as L
import simulator as S
import evaluate as E

OUT = sys.argv[2]
NAMES = sys.argv[3].split(',') if len(sys.argv) > 3 else \
    ['E1', 'E2z', 'F_sig@1', 'F_sig', 'F_hv20', 'G_impIC', 'G_consensus', 'F_sig+G_impIC', 'F_sig+G_consensus', 'F_hv20+G_mkthv']


def qlib_bt(score, nmax_day, universe, start, end, topk=30, cand=60, tau=0.0):
    from qlib.contrib.strategy import TopkDropoutStrategy
    from qlib.contrib.evaluate import backtest_daily, risk_analysis
    from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO

    class Strat(TopkDropoutStrategy):
        def generate_trade_decision(self, execute_result=None):
            step = self.trade_calendar.get_trade_step()
            t0, t1 = self.trade_calendar.get_step_time(step)
            p0, p1 = self.trade_calendar.get_step_time(step, shift=1)
            sig = self.signal.get_signal(start_time=p0, end_time=p1)
            if sig is None:
                return TradeDecisionWO([], self)
            m = sig['score'] if isinstance(sig, pd.DataFrame) else sig
            n_max = int(nmax_day.get(pd.Timestamp(p0).normalize(), nmax_day.get('default')))
            pos = copy.deepcopy(self.trade_position)
            held = list(pos.get_stock_list())
            forced = [h for h in held if h not in m.index or np.isnan(m.get(h, np.nan))]
            hs = [h for h in held if h not in forced]
            pool = [c for c in m.sort_values(ascending=False).index if c not in held][:cand]
            sells, buys = (forced[:n_max] if n_max > 0 else list(forced)), []
            excess = len(held) - len(sells) - topk
            if excess > 0:
                extra = sorted(hs, key=lambda x: m[x])[:excess]
                sells += extra
                hs = [h for h in hs if h not in extra]
            nfill = max(0, topk - len(held) + len(sells))
            buys += pool[:nfill]
            pool = pool[nfill:]
            if pool and hs and n_max > len(sells):
                B, H = np.array(pool), np.array(hs)
                M = m[B].values[:, None] - m[H].values[None, :] - tau
                M = np.where(np.isnan(M), -np.inf, M)
                n_sw = len(sells)
                while n_sw < n_max:
                    j, i = np.unravel_index(np.argmax(M), M.shape)
                    if not M[j, i] > 0:
                        break
                    n_sw += 1
                    buys.append(str(B[j]))
                    sells.append(str(H[i]))
                    M[j, :] = -np.inf
                    M[:, i] = -np.inf
            cash = pos.get_cash()
            sell_orders, buy_orders = [], []
            for code in held:
                if code not in sells or not self.trade_exchange.is_stock_tradable(stock_id=code, start_time=t0, end_time=t1):
                    continue
                o = Order(stock_id=code, amount=pos.get_stock_amount(code=code), start_time=t0, end_time=t1, direction=Order.SELL)
                if self.trade_exchange.check_order(o):
                    sell_orders.append(o)
                    val, cost, _ = self.trade_exchange.deal_order(o, position=pos)
                    cash += val - cost
            value = cash * self.risk_degree / len(buys) if buys else 0
            for code in buys:
                if not self.trade_exchange.is_stock_tradable(stock_id=code, start_time=t0, end_time=t1):
                    continue
                price = self.trade_exchange.get_deal_price(stock_id=code, start_time=t0, end_time=t1, direction=OrderDir.BUY)
                factor = self.trade_exchange.get_factor(stock_id=code, start_time=t0, end_time=t1)
                amt = self.trade_exchange.round_amount_by_trade_unit(value / price, factor)
                buy_orders.append(Order(stock_id=code, amount=amt, start_time=t0, end_time=t1, direction=Order.BUY))
            return TradeDecisionWO(sell_orders + buy_orders, self)

    sig = pd.DataFrame({'score': score}).sort_index()
    strat = Strat(signal=sig, topk=topk, n_drop=max(1, int(nmax_day.get('default'))))
    rep, _ = backtest_daily(start_time=start, end_time=end, strategy=strat, account=100000000,
                            benchmark=S.BENCH[universe], exchange_kwargs={'deal_price': 'close', 'freq': 'day'})
    out = {}
    for key, r in [('nocost', rep['return'] - rep['bench']), ('cost', rep['return'] - rep['bench'] - rep['cost'])]:
        ra = risk_analysis(r, freq='day')['risk']
        out.update({f'{key}_AR': float(ra['annualized_return']), f'{key}_IR': float(ra['information_ratio']),
                    f'{key}_MDD': float(ra['max_drawdown'])})
    out['turnover'] = float(rep['turnover'].mean())
    return out


def job(arg):
    import qlib
    qlib.init(provider_uri=S.QLIB, region='cn')
    tag, uni, sset, seed = arg
    lo, hi = E.WIN[sset]
    hi = min(hi, '2026-11-10') if sset == 'oos' else hi
    d = L.load_run(tag, uni, 'full', seed, sset)
    G = d['G']
    U = {'sig': d['sig'], 'hvsig': d['hvsig'], 'hv20': d['hv20'], 'sig_shuf': S.shuffle_day(d['sig'], G, 0)}
    sd = E.score_defs()
    days = pd.DatetimeIndex(np.unique(d['dt']))
    C = {c: S.trailing_rank(S.day_conf(d, c, G)) for c in E.CONFS}
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(d['dt']), [str(x) for x in d['inst']]], names=['datetime', 'instrument'])
    res = {}
    for name in NAMES:
        sc, tau, c, q, nm_over = E.strategies()[name]
        u, g = sd[sc]
        raw = d['zmu'] if u is None else S.alpha(d['zmu'], U[u], g, G)
        score = pd.Series(L.zday(raw, G), index=idx)
        nm0 = nm_over or E.NMAX[uni]
        gate = {'default': nm0}
        if c is not None:
            gv = (S.timing_rule(C[c], q, 0.0) * nm0).astype(int)
            gate.update({dd: int(v) for dd, v in zip(days, gv)})
        res[name] = qlib_bt(score, gate, uni, lo, hi, tau=tau)
    return arg, res


if __name__ == '__main__':
    tasks = [(t, u, s, sd) for t in ['ic', 'base'] for u in ['csi300', 'csi800'] for s in ['eval', 'oos'] for sd in range(10)]
    if os.environ.get('ONLY'):
        tasks = [t for t in tasks if f'{t[0]}|{t[1]}|{t[2]}' in os.environ['ONLY'].split(',')]
    out = {}
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 24))) as ex:
        for arg, res in ex.map(job, tasks):
            out['|'.join(map(str, arg))] = res
            print('done', arg, {k: round(v['cost_IR'], 2) for k, v in res.items()}, flush=True)
            json.dump(out, open(OUT, 'w'), indent=1)
