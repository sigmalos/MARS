"""Uncertainty-aware dynamic turnover control (plan 2, direction E).

Daily decision (mean ranking unchanged, only the swaps are filtered):
  holdings H (top-k, equal weight), candidates B = the `cand` best-ranked non-held stocks;
  margin(j, i) = mu_j - mu_i - tau - kappa * U_ji,   U_ji = sqrt(sigma_j^2 + sigma_i^2)           mode 'gate'
               = (mu_j - mu_i) / (U_ji + eps) - kappa                                           mode 'z'
  greedily execute the swap with the largest positive margin, remove both stocks, repeat while swaps < n_max.
  Held stocks without a score (left the universe) or without a price are sold first (count towards n_max).
  mode 'score' : risk-adjusted ranking mu - kappa * sigma with fixed n_max swaps (TopkDropout-like, E4).
  tau = kappa = 0 with mode 'gate' reproduces a TopkDropout(n_drop = n_max) style rule (E1).
Timing as mars.backtest.topk_backtest: signal of day s -> trade at the close of s+1 -> return of s+2.
Costs: buy / sell rate on traded weight (1/k per swapped stock); equal-weight target, no drift.
"""
import numpy as np
import pandas as pd

N_YEAR = 252


def _risk(r):
    r = np.asarray(r)
    cs = np.cumsum(r)
    return {'AR': float(r.mean() * N_YEAR), 'IR': float(r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(N_YEAR)),
            'MDD': float((cs - np.maximum.accumulate(cs)).min()), 'vol': float(r.std(ddof=1) * np.sqrt(N_YEAR))}


class Panel:
    """Day x stock arrays of mu / sigma (signal days) aligned with the price calendar."""
    def __init__(self, inst, dt, mu, prices, sigma=None):
        cols = {c: i for i, c in enumerate(prices.close.columns)}
        days = np.unique(dt)
        self.days = pd.DatetimeIndex(days)
        di = np.searchsorted(days, dt)
        ci = np.array([cols.get(s, -1) for s in inst])
        ok = ci >= 0
        S = len(cols)
        self.mu = np.full((len(days), S), np.nan, np.float64)
        self.mu[di[ok], ci[ok]] = mu[ok]
        self.sigma = None
        if sigma is not None:
            self.sigma = np.full((len(days), S), np.nan, np.float64)
            self.sigma[di[ok], ci[ok]] = sigma[ok]
        pos = {d: i for i, d in enumerate(prices.cal)}
        self.t1 = np.array([pos.get(d, -10) + 1 for d in self.days])
        self.close = prices.close.values
        self.ret = prices.ret.values
        self.bench = prices.bench_ret.values
        self.cal = prices.cal


def simulate(P, topk=30, cand=60, n_max=3, tau=0.0, kappa=0.0, mode='gate', sigma=None, start=None, end=None,
             buy_cost=0.0005, sell_cost=0.0015, shuffle_seed=None):
    sig = P.sigma if sigma is None else sigma
    if shuffle_seed is not None:            # E7: shuffle sigma within each day's cross-section
        rng = np.random.RandomState(shuffle_seed)
        sig = sig.copy()
        for d in range(sig.shape[0]):
            v = np.where(~np.isnan(sig[d]))[0]
            sig[d, v] = sig[d, rng.permutation(v)]
    lo = pd.Timestamp(start) if start else None
    hi = pd.Timestamp(end) if end else None
    held = np.zeros(0, np.int64)
    out = {'date': [], 'gross': [], 'cost': [], 'bench': [], 'swaps': []}
    hold_age, ages_closed = {}, []
    for d in range(len(P.days)):
        t1 = P.t1[d]
        if t1 < 1 or t1 + 1 >= len(P.cal):
            continue
        t2 = t1 + 1
        if (lo is not None and P.cal[t1] < lo) or (hi is not None and P.cal[t2] > hi):
            continue
        mu = P.mu[d].copy()
        tradable = ~np.isnan(mu) & ~np.isnan(P.close[t1])
        score = mu - kappa * sig[d] if mode == 'score' else mu
        if len(held) == 0:
            new = np.where(tradable)[0]
            new = new[np.argsort(-score[new])][:topk]
            sells, buys = np.zeros(0, np.int64), new
        else:
            can_sell = ~np.isnan(P.close[t1, held])
            forced = held[can_sell & np.isnan(mu[held])]
            hs = held[can_sell & ~np.isnan(mu[held])]
            pool = np.where(tradable)[0]
            pool = pool[~np.isin(pool, held)]
            pool = pool[np.argsort(-score[pool])][:cand]
            sells, buys = list(forced[:n_max]), []
            pool_l = list(pool)
            nfill = max(0, topk - len(held) + len(sells))
            buys += pool_l[:nfill]
            pool_l = pool_l[nfill:]
            if mode == 'score':        # TopkDropout on the risk-adjusted score
                comb = np.concatenate([hs, np.array(pool_l, np.int64)])
                order = comb[np.argsort(-score[comb])]
                worst = [s for s in order[::-1] if s in set(hs)][:max(0, n_max - len(sells))]
                best = [s for s in order if s in set(pool_l)][:len(worst)]
                pairs = [(b, w) for b, w in zip(best, worst) if score[b] > score[w]]
                sells += [w for _, w in pairs]
                buys += [b for b, _ in pairs]
            else:
                B, Hh = np.array(pool_l, np.int64), np.array(hs, np.int64)
                if len(B) and len(Hh):
                    dm = mu[B][:, None] - mu[Hh][None, :]
                    U = np.sqrt(sig[d, B][:, None] ** 2 + sig[d, Hh][None, :] ** 2) if (kappa > 0 or mode == 'z') else 0.0
                    if mode == 'z':
                        M = dm / (U + 1e-8) - kappa
                        M = np.where(dm > tau, M, -np.inf) if tau > 0 else M
                    else:
                        M = dm - tau - kappa * U
                    M = np.where(np.isnan(M), -np.inf, M)
                    while len(sells) < n_max:
                        j, i = np.unravel_index(np.argmax(M), M.shape)
                        if not M[j, i] > 0:
                            break
                        buys.append(B[j])
                        sells.append(Hh[i])
                        M[j, :] = -np.inf
                        M[:, i] = -np.inf
            sells, buys = np.array(sells, np.int64), np.array(buys, np.int64)
        for s in sells:
            ages_closed.append(hold_age.pop(int(s), 0))
        held = np.concatenate([held[~np.isin(held, sells)], buys])
        for s in held:
            hold_age[int(s)] = hold_age.get(int(s), 0) + 1
        w = 1.0 / max(len(held), 1)
        r = np.nan_to_num(P.ret[t2, held], nan=0.0)
        out['date'].append(P.cal[t2])
        out['gross'].append(float(r.mean()) if len(held) else 0.0)
        first = len(out['date']) == 1
        out['cost'].append(buy_cost * w * len(buys) + (0 if first else sell_cost * w * len(sells)))
        out['bench'].append(float(P.bench[t2]))
        out['swaps'].append(len(sells))
    g, c, b = (np.array(out[k]) for k in ('gross', 'cost', 'bench'))
    ex_nc, ex_c = g - b, g - c - b
    m = {f'nocost_{k}': v for k, v in _risk(ex_nc).items()}
    m.update({f'cost_{k}': v for k, v in _risk(ex_c).items()})
    sw = np.array(out['swaps'][1:])
    m.update({'swaps_per_day': float(sw.mean()), 'turnover': float(sw.mean() / topk),
              'cum_cost': float(c.sum()), 'hold_days': float(np.mean(ages_closed)) if ages_closed else float('nan'),
              'n_days': len(g)})
    return m


def qlib_swap_backtest(mu, sigma, universe, start, end, topk=30, cand=60, n_max=3, tau=0.0, kappa=0.0, mode='gate',
                       benchmark=None, log=None):
    """Qlib backtest_daily (close price, default costs) of the swap rule above. mu / sigma: Series indexed by
    (datetime, instrument). Orders are generated exactly as TopkDropoutStrategy (sells first, equal cash split over
    the buys, limit / suspension checks of the exchange); only the choice of sells / buys differs."""
    import copy
    from qlib.contrib.strategy import TopkDropoutStrategy
    from qlib.contrib.evaluate import backtest_daily, risk_analysis
    from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
    from .backtest import BENCHMARK

    class SwapStrategy(TopkDropoutStrategy):
        def generate_trade_decision(self, execute_result=None):
            step = self.trade_calendar.get_trade_step()
            t0, t1 = self.trade_calendar.get_step_time(step)
            p0, p1 = self.trade_calendar.get_step_time(step, shift=1)
            sig = self.signal.get_signal(start_time=p0, end_time=p1)
            if sig is None:
                return TradeDecisionWO([], self)
            m, s = sig['mu'], sig['sigma']
            score = m - kappa * s if mode == 'score' else m
            pos = copy.deepcopy(self.trade_position)
            held = list(pos.get_stock_list())
            forced = [h for h in held if h not in m.index or np.isnan(m.get(h, np.nan))]
            hs = [h for h in held if h not in forced]
            pool = [c for c in score.sort_values(ascending=False).index if c not in held][:cand]
            sells, buys = forced[:n_max], []
            excess = len(held) - len(sells) - topk          # earlier sells that failed (suspension / limit)
            if excess > 0:
                extra = sorted([h for h in hs], key=lambda x: score[x])[:excess]
                sells += extra
                hs = [h for h in hs if h not in extra]
            nfill = max(0, topk - len(held) + len(sells))
            buys += pool[:nfill]
            pool = pool[nfill:]
            if mode == 'score':
                worst = sorted(hs, key=lambda x: score[x])[:max(0, n_max - len(sells))]
                for b, w in zip(pool, worst):
                    if score[b] > score[w]:
                        buys.append(b)
                        sells.append(w)
            elif pool and hs:
                B, H = np.array(pool), np.array(hs)
                dm = m[B].values[:, None] - m[H].values[None, :]
                U = np.sqrt(s[B].values[:, None] ** 2 + s[H].values[None, :] ** 2)
                M = dm / (U + 1e-8) - kappa if mode == 'z' else dm - tau - kappa * U
                if mode == 'z' and tau > 0:
                    M = np.where(dm > tau, M, -np.inf)
                M = np.where(np.isnan(M), -np.inf, M)
                n_sw = len(forced[:n_max])
                while n_sw < n_max:
                    j, i = np.unravel_index(np.argmax(M), M.shape)
                    if not M[j, i] > 0:
                        break
                    n_sw += 1
                    buys.append(str(B[j]))
                    sells.append(str(H[i]))
                    M[j, :] = -np.inf
                    M[:, i] = -np.inf
            if log is not None:
                log.append((str(t0), len(held), len(forced), len(sells), len(buys)))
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

    sig = pd.DataFrame({'mu': mu, 'sigma': sigma})
    sig.index = pd.MultiIndex.from_arrays([pd.DatetimeIndex(sig.index.get_level_values(0)),
                                           [str(x) for x in sig.index.get_level_values(1)]], names=['datetime', 'instrument'])
    sig = sig.sort_index()
    strat = SwapStrategy(signal=sig, topk=topk, n_drop=n_max)
    rep, _ = backtest_daily(start_time=start, end_time=end, strategy=strat, account=100000000,
                            benchmark=benchmark or BENCHMARK[universe], exchange_kwargs={'deal_price': 'close', 'freq': 'day'})
    out = {}
    for key, r in [('nocost', rep['return'] - rep['bench']), ('cost', rep['return'] - rep['bench'] - rep['cost'])]:
        ra = risk_analysis(r, freq='day')['risk']
        out.update({f'{key}_AR': float(ra['annualized_return']), f'{key}_IR': float(ra['information_ratio']),
                    f'{key}_MDD': float(ra['max_drawdown'])})
    out['turnover'] = float(rep['turnover'].mean())
    out['cum_cost'] = float(rep['cost'].sum())
    return out
