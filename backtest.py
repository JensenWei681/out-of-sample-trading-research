"""Choose the strategy on 2006-2017 only, then test the choice once on 2018-now.

Rule fixed before running: the candidate with the highest Sharpe ratio (return over T-bills) in the selection period
wins; signal sets are compared first with no timing, then timing rules are added to the winner.

Every month: signals from the close of the day before the last trading day, trades at the last trading day's close,
10 bp cost per unit of stock traded and 1 bp for T-bills, idle money (except the 2% cash buffer) in T-bills.

Survivorship bias: the universe is TODAY's S&P 500, so absolute returns are biased upward, more so further back.
The fair comparison is the equal-weighted universe, which has the same bias; SPY does not."""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from strategy import BASE as P, ROOT, ls_returns, ranks, signals, signal_weights, composite, exposure, prices, schedule, sp500_table, target

COST, COST_BILL = 10e-4, 1e-4
SELECT, HOLDOUT = ('2006-04', '2017-12'), ('2018-01', '2100-12')
CANDIDATES = {
    'mom+lowvol (current)': dict(signals=('mom', 'lowvol')),
    'rmom+lowvol': dict(signals=('rmom', 'lowvol')),
    'mom+lowvol+high52': dict(signals=('mom', 'lowvol', 'high52')),
    'mom+lowvol+indmom': dict(signals=('mom', 'lowvol', 'indmom')),
    'mom+lowvol+strev': dict(signals=('mom', 'lowvol', 'strev')),
    'all six': dict(signals=('mom', 'rmom', 'lowvol', 'high52', 'indmom', 'strev')),
    'all six, factor momentum': dict(signals=('mom', 'rmom', 'lowvol', 'high52', 'indmom', 'strev'), factor_momentum=True),
}


def load():
    table = sp500_table()
    px = prices(table.ticker.tolist())
    px = px[px.index.to_period('M') < pd.Timestamp.now().to_period('M')]  # drop the unfinished month
    stocks = px[table.ticker[table.ticker.isin(px.columns)]]
    reb, sig = schedule(px.index)
    fwd = stocks.reindex(reb).pct_change(fill_method=None).shift(-1)
    fwd.index = sig
    rk = ranks(signals(stocks, px['SPY'], table.set_index('ticker').sector, sig))
    d = dict(px=px, reb=reb, sig=sig, fwd=fwd, rk=rk, ls=ls_returns(rk, fwd),
             rf=pd.Series((px['^IRX'].ffill().reindex(reb) / 1200).values, index=sig),
             spy=pd.Series(px['SPY'].reindex(reb).pct_change().shift(-1).values, index=sig))
    return d


def run(d, p):
    score = composite(d['rk'], signal_weights(d['ls'], p))
    expo = exposure(d['px']['SPY'], d['px']['^IRX'], d['sig'], p.timing)
    rows, held, w_prev, bill_prev = [], [], pd.Series(dtype=float), 0.0
    for s, reb in zip(d['sig'][:-1], d['reb'][:-1]):
        if score.loc[s].notna().sum() < 300:
            continue
        w = target(score.loc[s], held, expo.loc[s], p)
        bill = (1 - p.cash_buffer) - w.sum()
        r, rf = d['fwd'].loc[s].reindex(w.index).fillna(0.0), d['rf'].loc[s]
        trade = w.sub(w_prev, fill_value=0).abs().sum()
        gross = (w * r).sum() + bill * rf
        rows.append({'month': reb.to_period('M') + 1, 'strategy': gross - COST * trade - COST_BILL * abs(bill - bill_prev),
                     'rf': rf, 'universe_ew': d['fwd'].loc[s].mean(), 'SPY': d['spy'].loc[s], 'traded': trade, 'exposure': w.sum()})
        total = (w * (1 + r)).sum() + bill * (1 + rf) + p.cash_buffer
        w_prev, bill_prev, held = w * (1 + r) / total, bill * (1 + rf) / total, list(w.index)
    return pd.DataFrame(rows).set_index('month')


def stats(bt, col, a, b):
    s = bt.loc[a:b]
    r, ex = s[col], s[col] - s.rf
    wealth = (1 + r).cumprod()
    out = {'CAGR%': 100 * (wealth.iloc[-1] ** (12 / len(r)) - 1), 'vol%': 100 * r.std() * np.sqrt(12),
           'Sharpe': ex.mean() / ex.std() * np.sqrt(12), 'maxDD%': 100 * (1 - wealth / wealth.cummax()).max()}
    if col == 'strategy':
        act = s.strategy - s.universe_ew
        out.update({'vs EW %/yr': 100 * act.mean() * 12, 'IR vs EW': act.mean() / act.std() * np.sqrt(12),
                    't(vs EW)': act.mean() / act.std() * np.sqrt(len(act)), 'turnover%/mo': 100 * s.traded.mean(),
                    'avg stocks%': 100 * s.exposure.mean()})
    return out


def table(results, period):
    return pd.DataFrame({k: stats(bt, 'strategy', *period) for k, bt in results.items()}).T


def main():
    pd.options.display.width = 200
    d = load()
    print(f'{len(d["sig"])} months of signals; selection {SELECT[0]} to {SELECT[1]}, holdout {HOLDOUT[0]} onward\n')

    step1 = {k: run(d, replace(P, **v)) for k, v in CANDIDATES.items()}
    t1 = table(step1, SELECT)
    print('STEP 1  signal sets, selection period only\n' + t1.round(2).to_string() + '\n')
    best = t1.Sharpe.idxmax()

    base = replace(P, **CANDIDATES[best])
    step2 = {f'{best} | {t}': run(d, replace(base, timing=t)) for t in ('none', 'vol', 'trend')}
    t2 = table(step2, SELECT)
    print('STEP 2  timing on the winning set, selection period only\n' + t2.round(2).to_string() + '\n')
    chosen = t2.Sharpe.idxmax()
    timing = chosen.split(' | ')[1]
    print(f'CHOSEN: {chosen}\n')

    final, current = step2[chosen], step1['mom+lowvol (current)']
    out = []
    for name, period in (('selection', SELECT), ('holdout', HOLDOUT)):
        out.append({'period': name, 'series': 'chosen', **stats(final, 'strategy', *period)})
        out.append({'period': name, 'series': 'current live strategy', **stats(current, 'strategy', *period)})
        out.append({'period': name, 'series': 'equal-weighted universe', **stats(final, 'universe_ew', *period)})
        out.append({'period': name, 'series': 'SPY', **stats(final, 'SPY', *period)})
    res = pd.DataFrame(out)
    print('STEP 3  one look at the holdout\n' + res.round(2).to_string(index=False))

    (ROOT / 'results').mkdir(exist_ok=True)
    pd.concat({'step1': t1, 'step2': t2}).to_csv(ROOT / 'results' / 'selection.csv')
    res.to_csv(ROOT / 'results' / 'holdout.csv', index=False)
    final.to_csv(ROOT / 'results' / 'chosen_monthly.csv')
    pd.DataFrame({k: v.strategy for k, v in {**step1, **step2}.items()}).to_csv(ROOT / 'results' / 'all_candidates_monthly.csv')
    print(f'\nSELECTED = dict(signals={CANDIDATES[best]["signals"]}, '
          f'factor_momentum={CANDIDATES[best].get("factor_momentum", False)}, timing={timing!r})')


if __name__ == '__main__':
    sys.exit(main())
