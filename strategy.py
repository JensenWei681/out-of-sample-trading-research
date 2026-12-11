"""Strategy shared by the backtest and the live trader: universe, prices, signals, timing and the target portfolio.

Long-only, large US stocks (today's S&P 500), rebalanced at the close of the last trading day of each month on
signals computed from the previous day's close. Every component comes from a published, widely replicated paper:

Stock selection (each signal is ranked across stocks; higher = better):
  mom     12-1 month momentum                                    Jegadeesh & Titman (1993)
  rmom    residual momentum: 12-1 month residuals from a 36-month
          market regression, divided by their volatility         Blitz, Huij & Martens (2011)
  lowvol  low 12-month volatility                                Ang, Hodrick, Xing & Zhang (2006); Frazzini & Pedersen (2014)
  high52  price relative to its 52-week high                     George & Hwang (2004)
  indmom  12-1 month momentum of the stock's GICS sector          Moskowitz & Grinblatt (1999)
  strev   1-month reversal (last month's losers)                 Jegadeesh (1990); Lehmann (1990)
  Factor momentum: use only the signals whose top-minus-bottom
  quintile return was positive over the past 12 months           Ehsani & Linnainmaa (2022); Gupta & Kelly (2019)

Timing (fraction of the portfolio in stocks; the rest goes to T-bills, BIL in the live account):
  vol     scale down when the market's last-month volatility is
          above its long-run median                              Moreira & Muir (2017)
  trend   hold stocks only while the market's 12-month return
          beats T-bills                                          Moskowitz, Ooi & Pedersen (2012)

Execution: a holding buffer to cut turnover (Novy-Marx & Velikov 2016) and market-on-close orders, so fills happen
at the closing auction, where spreads are smallest and the price is the one the backtest assumes."""
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
SIGNALS = ('mom', 'rmom', 'lowvol', 'high52', 'indmom', 'strev')
EXTRA = ['SPY', 'BIL', '^IRX']  # market, T-bill ETF (live cash), 13-week T-bill yield (backtest cash return)


@dataclass(frozen=True)
class Params:
    signals: tuple = ('mom', 'lowvol')
    factor_momentum: bool = False
    timing: str = 'none'      # 'none', 'vol' or 'trend'
    n_hold: int = 40          # stocks held
    keep_rank: int = 80       # buffer: a held stock stays while it ranks in the top keep_rank
    max_weight: float = 0.05  # cap per stock
    cash_buffer: float = 0.02  # fraction of equity never invested


BASE = Params()
# Chosen by backtest.py on 2006-2017 only (highest Sharpe): no extra signal beat momentum + low volatility,
# and volatility timing raised the Sharpe ratio from 0.90 to 1.15. In the 2018-now holdout it did NOT hold up
# (Sharpe 0.46 vs 0.71 for SPY); see results/holdout.csv. It runs on paper as a live out-of-sample test.
P = Params(signals=('mom', 'lowvol'), factor_momentum=False, timing='vol')


def sp500_table(refresh=False):
    """Current S&P 500 members and GICS sectors from Wikipedia, cached for a week. Yahoo uses '-' where the list uses '.'."""
    f = CACHE / 'sp500.csv'
    if f.exists() and not refresh and time.time() - f.stat().st_mtime < 7 * 86400:
        t = pd.read_csv(f)
        if 'sector' in t:
            return t
    html = requests.get('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
                        headers={'User-Agent': 'algo-trader-research/0.1'}, timeout=30).text
    raw = pd.read_html(io.StringIO(html))[0]
    t = pd.DataFrame({'ticker': raw['Symbol'].astype(str).str.replace('.', '-', regex=False), 'sector': raw['GICS Sector']})
    CACHE.mkdir(exist_ok=True)
    t.to_csv(f, index=False)
    return t


def sp500_tickers():
    return sp500_table().ticker.tolist()


def prices(tickers, start='2003-01-01', max_age_hours=12):
    """Daily dividend-adjusted closes from Yahoo Finance (plus SPY, BIL and ^IRX), cached for max_age_hours."""
    f = CACHE / 'prices.parquet'
    want = set(tickers) | set(EXTRA)
    if f.exists() and time.time() - f.stat().st_mtime < max_age_hours * 3600:
        px = pd.read_parquet(f)
        if want <= set(px.columns) and px.index[0] <= pd.Timestamp(start) + pd.Timedelta(days=10):
            return px
    import yfinance as yf
    px = yf.download(sorted(want), start=start, auto_adjust=True, progress=False, threads=True)['Close']
    px = px.dropna(how='all')
    CACHE.mkdir(exist_ok=True)
    px.to_parquet(f)
    return px


def schedule(idx):
    """Rebalance dates (last trading day of each month) and signal dates (the trading day before each)."""
    reb = pd.DatetimeIndex(idx.to_series().groupby(idx.to_period('M')).max().values)
    pos = idx.get_indexer(reb)
    keep = pos > 0
    return reb[keep], idx[pos[keep] - 1]


def resid_mom(pm, mkt, window=36):
    """Blitz-Huij-Martens residual momentum on monthly prices pm (dates x stocks) and market prices mkt."""
    R, M = pm.pct_change(fill_method=None).values, mkt.pct_change().values
    out = np.full(R.shape, np.nan)
    for t in range(window, len(R)):
        W, m = R[t - window + 1:t + 1], M[t - window + 1:t + 1]
        ok = ~np.isnan(W).any(0)
        if not ok.any() or np.isnan(m).any():
            continue
        Wd, md = W[:, ok] - W[:, ok].mean(0), m - m.mean()
        e = (Wd - np.outer(md, md @ Wd / (md @ md)))[-12:-1]  # residuals of months t-11..t-1; skip the latest month
        out[t, ok] = e.mean(0) / e.std(0, ddof=1)
    return pd.DataFrame(out, index=pm.index, columns=pm.columns)


def signals(px, spy, sector, sig_dates):
    """Raw signal values (higher = better) at each signal date, one DataFrame (dates x stocks) per signal."""
    ret = px.pct_change(fill_method=None)
    at = lambda df: df.reindex(sig_dates)
    out = {'mom': at(px.shift(21) / px.shift(252) - 1),
           'lowvol': -at(ret.rolling(252, min_periods=200).std()),
           'high52': at(px / px.rolling(252, min_periods=200).max()),
           'strev': -at(px / px.shift(21) - 1)}
    sec = sector.reindex(px.columns).fillna('Unknown').values
    out['indmom'] = out['mom'].T.groupby(sec).transform('mean').T.where(out['mom'].notna())
    out['rmom'] = resid_mom(at(px), at(spy))
    return out


def ranks(sig):
    return {k: v.rank(axis=1, pct=True) for k, v in sig.items()}


def ls_returns(rk, fwd):
    """Top-minus-bottom quintile return of each signal over the month after each signal date."""
    return pd.DataFrame({k: fwd.where(r >= 0.8).mean(1) - fwd.where(r <= 0.2).mean(1) for k, r in rk.items()})


def signal_weights(ls, p=P):
    """Weight of each signal at each date: 1 for all, or (factor momentum) 1 only if its past-12-month return was positive."""
    names = list(p.signals)
    w = pd.DataFrame(1.0, index=ls.index, columns=names)
    if p.factor_momentum:
        trail = ls[names].rolling(12, min_periods=12).mean().shift(1)  # row j uses returns realised before date j
        on = (trail > 0).astype(float)
        on[trail.isna()] = 1.0
        on.loc[on.sum(1) == 0] = 1.0
        w = on
    return w


def composite(rk, w):
    """Weighted mean of the signal ranks; a stock needs every signal."""
    num = sum(rk[k].mul(w[k], axis=0) for k in w.columns)
    has_all = sum(rk[k].notna().astype(int) for k in w.columns) == len(w.columns)
    return (num.div(w.sum(1), axis=0)).where(has_all)


def exposure(spy, irx, sig_dates, kind):
    """Fraction of the portfolio in stocks at each signal date."""
    if kind == 'none':
        return pd.Series(1.0, index=sig_dates)
    r = spy.pct_change()
    if kind == 'vol':
        rv = r.rolling(21).std() * np.sqrt(252)
        e = (rv.expanding(252).median() / rv).clip(upper=1.0)
    elif kind == 'trend':
        excess = spy / spy.shift(252) - 1 - (irx.ffill() / 100).rolling(252).mean()
        e = (excess > 0).astype(float).where(excess.notna())
    else:
        raise ValueError(kind)
    return e.reindex(sig_dates).fillna(1.0)


def target(score_row, held, expo=1.0, p=P):
    """Stock weights: keep held stocks still in the top keep_rank, fill up to n_hold from the top, equal weights x exposure."""
    s = score_row.dropna().sort_values(ascending=False, kind='stable')
    rank = pd.Series(np.arange(1, len(s) + 1), index=s.index)
    keep = sorted((t for t in held if t in rank.index and rank[t] <= p.keep_rank), key=lambda t: rank[t])[:p.n_hold]
    new = [t for t in s.index if t not in keep][:p.n_hold - len(keep)]
    names = keep + new
    w = min((1 - p.cash_buffer) / max(len(names), 1), p.max_weight) * expo
    return pd.Series(w, index=names, dtype=float)


def scores_at(px, spy, irx, sector, sig_dates, fwd, p=P):
    """Composite scores and stock exposure at each signal date. fwd holds next-month stock returns (NaN where unknown)."""
    rk = ranks(signals(px, spy, sector, sig_dates))
    w = signal_weights(ls_returns(rk, fwd), p)
    return composite(rk, w), exposure(spy, irx, sig_dates, p.timing), w
