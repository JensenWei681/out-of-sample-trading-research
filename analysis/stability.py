import numpy as np, pandas as pd
pd.options.display.width = 200
c = pd.read_csv('results/chosen_monthly.csv', index_col=0)
a = pd.read_csv('results/all_candidates_monthly.csv', index_col=0)
c.index = pd.PeriodIndex(c.index, freq='M'); a.index = pd.PeriodIndex(a.index, freq='M')
df = pd.DataFrame({'chosen': c.strategy, 'no timing': a['mom+lowvol (current)'], 'EW': c.universe_ew, 'SPY': c.SPY, 'rf': c.rf, 'expo': c.exposure}).dropna()
print('months', len(df), df.index[0], df.index[-1])
yr = (1 + df[['chosen', 'no timing', 'EW', 'SPY']]).groupby(df.index.year).prod() - 1
yr['beat SPY'] = np.where(yr.chosen > yr.SPY, 'yes', 'no')
yr['avg stocks%'] = (100 * df.expo.groupby(df.index.year).mean()).round(0)
print((100 * yr[['chosen', 'no timing', 'EW', 'SPY']]).round(1).join(yr[['beat SPY', 'avg stocks%']]).to_string())
print('years beating SPY:', (yr.chosen > yr.SPY).sum(), 'of', len(yr), '; positive years:', (yr.chosen > 0).sum())

def sharpe(r, rf): e = r - rf; return e.mean() / e.std() * np.sqrt(12)
for name, (lo, hi) in {'2006-04..2010': ('2006-04', '2010-12'), '2011-2015': ('2011', '2015'), '2016-2020': ('2016', '2020'), '2021-2026': ('2021', '2026')}.items():
    s = df.loc[lo:hi]
    print(name, {k: round(sharpe(s[k], s.rf), 2) for k in ('chosen', 'no timing', 'EW', 'SPY')})

for n in (12, 36, 60):
    w = np.log1p(df[['chosen', 'SPY', 'EW']]).rolling(n).sum().dropna()
    print(f'rolling {n}m: chosen beat SPY {100*(w.chosen > w.SPY).mean():.0f}% of windows, beat EW {100*(w.chosen > w.EW).mean():.0f}%, chosen positive {100*(w.chosen > 0).mean():.0f}%')
rs = ((df.chosen - df.rf).rolling(36).mean() / (df.chosen - df.rf).rolling(36).std() * np.sqrt(12)).dropna()
print('rolling 36m Sharpe: min %.2f  median %.2f  max %.2f; share > 0: %.0f%%' % (rs.min(), rs.median(), rs.max(), 100 * (rs > 0).mean()))
print(rs.groupby(rs.index.year).last().round(2).to_string())

up, dn = df.SPY > 0, df.SPY <= 0
print('beta to SPY %.2f' % np.polyfit(df.SPY, df.chosen, 1)[0])
print('avg month when SPY up:   chosen %.2f%%  SPY %.2f%%' % (100 * df.chosen[up].mean(), 100 * df.SPY[up].mean()))
print('avg month when SPY down: chosen %.2f%%  SPY %.2f%%' % (100 * df.chosen[dn].mean(), 100 * df.SPY[dn].mean()))
for k in ('chosen', 'SPY', 'EW'):
    wlt = (1 + df[k]).cumprod(); dd = 1 - wlt / wlt.cummax()
    trough = dd.idxmax(); rec = wlt[trough:][wlt[trough:] >= wlt[:trough].max()]
    print(f'{k}: max drawdown {100*dd.max():.1f}% at {trough}, recovered {rec.index[0] if len(rec) else "not yet"}; growth of $1: {wlt.iloc[-1]:.2f}')
