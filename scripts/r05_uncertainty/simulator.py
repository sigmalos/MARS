"""Round-5 vectorised top-k simulator (extends mars/swap.simulate, gate mode with tau = kappa = 0, i.e. a
TopkDropout(n_drop = n_max)-like rule) with three uncertainty hooks:
  score     ranking score (mu, or an uncertainty-calibrated alpha)                       [day x stock]
  wraw      raw position weights inside the held set (None = equal weight)              [day x stock]
  nmax      per-signal-day swap cap (int or array; 0 = do not trade that day)
  tau       swap only if score(buy) - score(sell) > tau (round-4 E2 rule; use a per-day z-scored score)
  expo      per-signal-day exposure a_t in [0, 1] to the active portfolio; 1 - a_t is held in the benchmark
            (index ETF / future, cost ETF_COST per unit traded)
Timing as mars.backtest: signal of day s -> trade at the close of s+1 -> return of s+2.
Costs: buy 0.05% / sell 0.15% on |change| of the target stock weights (no drift, as mars/swap.simulate).
Excess return_t = a_t * (sum_i w_i r_i - r_bench) - cost_t.
"""
import numpy as np
import pandas as pd

N_YEAR = 252
ETF_COST = 0.0001
QLIB = '/data/dataset/qlib_cn_chenditc/extracted/qlib_bin'
BENCH = {'csi300': 'SH000300', 'csi800': 'SH000906'}


def risk(r):
    r = np.asarray(r)
    cs = np.cumsum(r)
    return {'AR': float(r.mean() * N_YEAR), 'IR': float(r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(N_YEAR)),
            'MDD': float((cs - np.maximum.accumulate(cs)).min()), 'vol': float(r.std(ddof=1) * np.sqrt(N_YEAR))}


class Panel:
    def __init__(self, inst, dt, prices, **arrays):
        cols = {c: i for i, c in enumerate(prices.close.columns)}
        days = np.unique(dt)
        self.days = pd.DatetimeIndex(days)
        di = np.searchsorted(days, dt)
        ci = np.array([cols.get(s, -1) for s in inst])
        ok = ci >= 0
        self.A = {}
        for k, v in arrays.items():
            M = np.full((len(days), len(cols)), np.nan, np.float64)
            M[di[ok], ci[ok]] = v[ok]
            self.A[k] = M
        pos = {d: i for i, d in enumerate(prices.cal)}
        self.t1 = np.array([pos.get(d, -10) + 1 for d in self.days])
        self.close = prices.close.values
        self.ret = prices.ret.values
        self.bench = prices.bench_ret.values
        self.cal = prices.cal

    def __getitem__(self, k):
        return self.A[k]


def simulate(P, score, topk=30, cand=60, nmax=3, tau=0.0, wraw=None, expo=None, start=None, end=None,
             buy_cost=0.0005, sell_cost=0.0015, daily=False):
    lo = pd.Timestamp(start) if start else None
    hi = pd.Timestamp(end) if end else None
    nd = len(P.days)
    nmax = np.full(nd, nmax) if np.isscalar(nmax) else np.asarray(nmax)
    expo = np.ones(nd) if expo is None else np.asarray(expo, np.float64)
    held = np.zeros(0, np.int64)
    w_prev = {}
    a_prev = None
    out = {'date': [], 'act': [], 'cost': [], 'swaps': [], 'expo': [], 'turn': []}
    for d in range(nd):
        t1 = P.t1[d]
        if t1 < 1 or t1 + 1 >= len(P.cal):
            continue
        t2 = t1 + 1
        if (lo is not None and P.cal[t1] < lo) or (hi is not None and P.cal[t2] > hi):
            continue
        sc = score[d]
        tradable = ~np.isnan(sc) & ~np.isnan(P.close[t1])
        n_cap = int(nmax[d])
        if len(held) == 0:
            new = np.where(tradable)[0]
            sells, buys = np.zeros(0, np.int64), new[np.argsort(-sc[new])][:topk]
        else:
            can_sell = ~np.isnan(P.close[t1, held])
            forced = held[can_sell & np.isnan(sc[held])]
            hs = held[can_sell & ~np.isnan(sc[held])]
            pool = np.where(tradable)[0]
            pool = pool[~np.isin(pool, held)]
            pool = pool[np.argsort(-sc[pool])][:cand]
            sells, buys = list(forced[:max(n_cap, 0) if n_cap > 0 else len(forced)]), []
            pool_l = list(pool)
            nfill = max(0, topk - len(held) + len(sells))
            buys += pool_l[:nfill]
            pool_l = pool_l[nfill:]
            B, Hh = np.array(pool_l, np.int64), np.array(hs, np.int64)
            if len(B) and len(Hh) and n_cap > len(sells):
                M = sc[B][:, None] - sc[Hh][None, :] - tau
                M = np.where(np.isnan(M), -np.inf, M)
                while len(sells) < n_cap:
                    j, i = np.unravel_index(np.argmax(M), M.shape)
                    if not M[j, i] > 0:
                        break
                    buys.append(B[j])
                    sells.append(Hh[i])
                    M[j, :] = -np.inf
                    M[:, i] = -np.inf
            sells, buys = np.array(sells, np.int64), np.array(buys, np.int64)
        held = np.concatenate([held[~np.isin(held, sells)], buys]).astype(np.int64)
        if wraw is None:
            w = np.full(len(held), 1.0 / max(len(held), 1))
        else:
            v = wraw[d, held]
            v = np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v) if np.isfinite(v).any() else 1.0)
            w = v / v.sum()
        a = float(expo[d])
        wn = {int(s): a * x for s, x in zip(held, w)}
        keys = set(wn) | set(w_prev)
        dw = np.array([wn.get(k, 0.0) - w_prev.get(k, 0.0) for k in keys])
        cost = buy_cost * dw[dw > 0].sum() + sell_cost * (-dw[dw < 0]).sum() * (0 if a_prev is None else 1)
        cost += ETF_COST * abs(a - (1.0 if a_prev is None else a_prev)) if a_prev is not None or a < 1 else 0.0
        r = np.nan_to_num(P.ret[t2, held], nan=0.0)
        out['date'].append(P.cal[t2])
        out['act'].append(a * (float((w * r).sum()) - float(P.bench[t2])))
        out['cost'].append(cost)
        out['swaps'].append(len(sells))
        out['expo'].append(a)
        out['turn'].append(float(np.abs(dw).sum()))
        w_prev, a_prev = wn, a
    act, c = np.array(out['act']), np.array(out['cost'])
    m = {f'nocost_{k}': v for k, v in risk(act).items()}
    m.update({f'cost_{k}': v for k, v in risk(act - c).items()})
    m.update({'turnover': float(np.mean(out['turn'][1:])), 'swaps_per_day': float(np.mean(out['swaps'][1:])),
              'mean_expo': float(np.mean(out['expo'])), 'n_days': len(act)})
    if daily:
        m['daily'] = pd.DataFrame({'act': act, 'cost': c, 'expo': out['expo']}, index=pd.DatetimeIndex(out['date']))
    return m


def prices_for(uni, inst, lo, hi):
    from mars import backtest as bt
    s0 = str(np.datetime64(lo) - np.timedelta64(40, 'D'))
    e0 = str(np.datetime64(hi) + np.timedelta64(20, 'D'))
    return bt.PriceData(QLIB, sorted(set(inst)), start=s0, end=e0, benchmark=BENCH[uni])


# ---------------------------------------------------------------- uncertainty transforms
def day_median_ratio(u, G):
    out = np.full(len(u), np.nan)
    for s, e in G:
        out[s:e] = u[s:e] / np.nanmedian(u[s:e])
    return out


def alpha(zmu, u, gamma, G):
    """volatility-calibrated alpha  z(mu) * (u / median_day(u)) ** gamma."""
    return zmu * day_median_ratio(u, G) ** gamma


def shuffle_day(u, G, seed=0):
    rng = np.random.RandomState(seed)
    out = u.copy()
    for s, e in G:
        out[s:e] = u[s:e][rng.permutation(e - s)]
    return out


def day_conf(d, kind, G):
    """day-level confidence (one value per signal day, larger = more confident)."""
    v = []
    for s, e in G:
        mu, sig = d['mu'][s:e], d['sig'][s:e]
        if kind == 'impIC':          # model-implied IC from the decoupled predictive distribution
            sdm = mu.std()
            v.append(sdm / np.sqrt(sdm ** 2 + np.mean(sig ** 2)))
        elif kind == 'sdmu':         # control: dispersion of the mean forecast only (no uncertainty)
            v.append(mu.std())
        elif kind == 'invsig':       # control: average predicted scale only
            v.append(-np.mean(sig))
        elif kind == 'mkthv':        # control: market-wide historical volatility
            v.append(np.nanmean(d['hv20'][s:e]))
        elif kind == 'consensus':    # epistemic: agreement of the epoch snapshots
            v.append(-np.mean(d['epo'][s:e]))
        else:
            raise ValueError(kind)
    return np.array(v)


def trailing_rank(c, W=120, warm=20):
    """causal percentile of c_t among c_{t-W..t-1}; NaN for the first `warm` days."""
    r = np.full(len(c), np.nan)
    for t in range(len(c)):
        past = c[max(0, t - W):t]
        if len(past) >= warm:
            r[t] = (past < c[t]).mean() + 0.5 * (past == c[t]).mean()
    return r


def timing_rule(rank, tau, a_lo):
    """exposure / gate from the trailing rank: 1 on normal days, a_lo when rank < tau (warm-up days: 1)."""
    x = np.ones(len(rank))
    x[np.isfinite(rank) & (rank < tau)] = a_lo
    return x
