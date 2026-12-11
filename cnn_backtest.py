"""A + B: chart-CNN stock selection (Jiang, Kelly & Xiu 2023) with cost-aware partial trading
(Garleanu & Pedersen 2013; Jensen, Kelly, Malamud & Pedersen 2024).

Every rebalance day D (weekly = every 5th trading day; monthly = last trading day of the month):
  signal  = CNN up-probabilities from the image ending the day before D, ranked across stocks;
            score = a * rank(5-day prob) + (1 - a) * rank(20-day prob)
  aim     = the top 40 stocks, equal weight, 98% invested
  trade   = move only a fraction s of the way from the current (drifted) weights to the aim;
            leftovers under 0.2% that are not in the aim are sold
  costs   = 10 bp per unit traded (5 bp shown for reference)

Selection rule, fixed in advance: highest Sharpe ratio (over T-bills) net of 10 bp costs on trades in 2011-2017;
the winner is then tested once on 2018-now. The CNN itself was trained only on 2003-2010."""
import numpy as np
import pandas as pd

from pathlib import Path
ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
SELECT, HOLDOUT = ('2011-01-01', '2017-12-31'), ('2018-01-01', '2100-01-01')
N_HOLD, INVEST, DUST = 40, 0.98, 0.002
CANDIDATES = {f'weekly a={a} s={s}': dict(freq='W', a=a, s=s) for a in (1.0, 0.5, 0.0) for s in (1.0, 0.5, 0.25)}
CANDIDATES['monthly a=0.0 s=1.0'] = dict(freq='M', a=0.0, s=1.0)


def load():
    p5, p20 = pd.read_parquet(RES / 'cnn_p5.parquet'), pd.read_parquet(RES / 'cnn_p20.parquet')
    close = pd.read_parquet(ROOT / 'cache' / 'ohlcv_close.parquet').reindex(columns=p5.columns)
    px = pd.read_parquet(ROOT / 'cache' / 'prices.parquet')
    idx = close.index[close.index >= '2011-01-01']
    idx = idx[idx.to_period('M') < pd.Timestamp.now().to_period('M')]   # finished months only
    return dict(p5=p5, p20=p20, close=close, spy=px['SPY'].reindex(close.index), irx=px['^IRX'].ffill().reindex(close.index).ffill(), idx=idx)


def dates(d, freq):
    idx = d['idx']
    if freq == 'W':
        return idx[::5]
    return pd.DatetimeIndex(idx.to_series().groupby(idx.to_period('M')).max().values)


def run(d, freq, a, s, n_hold=N_HOLD):
    D = dates(d, freq)
    close, all_idx = d['close'], d['close'].index
    prev_day = {x: all_idx[all_idx.get_loc(x) - 1] for x in D}
    rows, w = [], pd.Series(dtype=float)
    for t, t1 in zip(D[:-1], D[1:]):
        sd = prev_day[t]
        r5, r20 = d['p5'].loc[sd].rank(pct=True), d['p20'].loc[sd].rank(pct=True)
        score = (a * r5 + (1 - a) * r20).dropna()
        if len(score) < 300:
            continue
        aim = pd.Series(INVEST / n_hold, index=score.nlargest(n_hold).index)
        new = w.add(s * aim.sub(w, fill_value=0), fill_value=0)
        new[(new < DUST) & ~new.index.isin(aim.index)] = 0
        new = new[new > 0]
        trade = new.sub(w, fill_value=0).abs().sum()
        ret = (close.loc[t1] / close.loc[t] - 1)
        r = ret.reindex(new.index).fillna(0.0)
        rf = d['irx'].loc[t] / 100 * (t1 - t).days / 365
        gross = (new * r).sum() + (1 - new.sum()) * rf
        rows.append({'date': t1, 'gross': gross, 'traded': trade, 'rf': rf, 'n': len(new),
                     'ew': ret[score.index].mean(), 'spy': d['spy'].loc[t1] / d['spy'].loc[t] - 1})
        grown = new * (1 + r)
        w = grown / (grown.sum() + (1 - new.sum()) * (1 + rf))
    bt = pd.DataFrame(rows).set_index('date')
    bt['net10'] = bt.gross - 10e-4 * bt.traded
    bt['net5'] = bt.gross - 5e-4 * bt.traded
    return bt


def stats(bt, col, a, b):
    s = bt.loc[a:b]
    per_year = len(s) / ((s.index[-1] - s.index[0]).days / 365.25)
    r, ex = s[col], s[col] - s.rf
    w = (1 + r).cumprod()
    out = {'CAGR%': 100 * (w.iloc[-1] ** (per_year / len(r)) - 1), 'vol%': 100 * r.std() * np.sqrt(per_year),
           'Sharpe': ex.mean() / ex.std() * np.sqrt(per_year), 'maxDD%': 100 * (1 - w / w.cummax()).max()}
    if col.startswith(('net', 'gross')):
        act = r - s.ew
        out.update({'vs EW %/yr': 100 * act.mean() * per_year, 't(vs EW)': act.mean() / act.std() * np.sqrt(len(act)),
                    'turnover %/yr': 100 * s.traded.mean() * per_year, 'stocks': s.n.mean()})
    return out


def signal_quality(d, a, b):
    """Weekly rank correlation of each probability with the next 5/20-day return, and the paper's decile long-short."""
    D = dates(d, 'W')
    D = D[(D >= a) & (D <= b)]
    close, all_idx = d['close'], d['close'].index
    out = []
    for t in D[:-4]:
        sd = all_idx[all_idx.get_loc(t) - 1]
        i = all_idx.get_loc(t)
        f5 = close.iloc[i + 5] / close.iloc[i] - 1
        f20 = close.iloc[i + 20] / close.iloc[i] - 1 if i + 20 < len(all_idx) else f5 * np.nan
        p5, p20 = d['p5'].loc[sd], d['p20'].loc[sd]
        q = p5.rank(pct=True)
        out.append({'IC5': p5.corr(f5, method='spearman'), 'IC20': p20.corr(f20, method='spearman'),
                    'LS5': f5[q > 0.9].mean() - f5[q <= 0.1].mean()})
    o = pd.DataFrame(out)
    return {'IC 5d': o.IC5.mean(), 't(IC 5d)': o.IC5.mean() / o.IC5.std() * np.sqrt(len(o)),
            'IC 20d': o.IC20.mean(), 'decile L-S 5d Sharpe (gross)': o.LS5.mean() / o.LS5.std() * np.sqrt(52)}


def main():
    pd.options.display.width = 200
    d = load()
    print('Signal quality (CNN trained on 2003-2010 only):')
    print(pd.DataFrame({'2011-2017': signal_quality(d, *SELECT), '2018-now': signal_quality(d, *HOLDOUT)}).round(4).to_string(), '\n')

    res = {k: run(d, **v) for k, v in CANDIDATES.items()}
    t1 = pd.DataFrame({k: stats(bt, 'net10', *SELECT) for k, bt in res.items()}).T
    t1['Sharpe gross'] = [stats(bt, 'gross', *SELECT)['Sharpe'] for bt in res.values()]
    print('SELECTION 2011-2017, net of 10 bp\n' + t1.round(2).to_string() + '\n')
    best = t1.Sharpe.idxmax()
    print('CHOSEN:', best, '\n')

    bt = res[best]
    old = pd.read_csv(RES / 'chosen_monthly.csv', index_col=0)
    old.index = pd.PeriodIndex(old.index, freq='M').to_timestamp(how='end').normalize()
    rows = []
    for name, per in (('selection', SELECT), ('holdout', HOLDOUT)):
        for lab, col in (('CNN chosen, 10 bp', 'net10'), ('CNN chosen, 5 bp', 'net5'), ('CNN chosen, no costs', 'gross'),
                         ('equal-weighted universe', 'ew'), ('SPY', 'spy')):
            rows.append({'period': name, 'series': lab, **stats(bt, col, *per)})
        o = old.rename(columns={'strategy': 'net10', 'universe_ew': 'ew'}).assign(traded=old.traded, n=40)
        rows.append({'period': name, 'series': 'old mom+lowvol+vol timing', **stats(o, 'net10', *per)})
    out = pd.DataFrame(rows)
    print('ONE LOOK AT THE HOLDOUT\n' + out.round(2).to_string(index=False))
    act = bt.loc[HOLDOUT[0]:, 'net10'] - bt.loc[HOLDOUT[0]:, 'ew']
    yr = act.groupby(act.index.year).sum() * 100
    print('\nholdout, net minus EW by year (% points): ' + ' '.join(f'{y}:{v:+.1f}' for y, v in yr.items()))

    t1.to_csv(RES / 'cnn_selection.csv')
    out.to_csv(RES / 'cnn_holdout.csv', index=False)
    bt.to_csv(RES / 'cnn_chosen_series.csv')
    pd.DataFrame({k: v.net10 for k, v in res.items()}).to_csv(RES / 'cnn_all_candidates.csv')


if __name__ == '__main__':
    main()
