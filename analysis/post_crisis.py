import numpy as np, pandas as pd
c = pd.read_csv('results/chosen_monthly.csv', index_col=0); c.index = pd.PeriodIndex(c.index, freq='M')
a = pd.read_csv('results/all_candidates_monthly.csv', index_col=0); a.index = pd.PeriodIndex(a.index, freq='M')
c['no timing'] = a['mom+lowvol (current)']
def st(r, rf):
    w = (1 + r).cumprod(); e = r - rf
    return f'CAGR {100*(w.iloc[-1]**(12/len(r))-1):5.1f}%  vol {100*r.std()*np.sqrt(12):4.1f}%  Sharpe {e.mean()/e.std()*np.sqrt(12):.2f}  maxDD {100*(1-w/w.cummax()).max():4.1f}%  $1->{w.iloc[-1]:.2f}'
for start in ('2009-07', '2010-01'):
    s = c.loc[start:]
    print(f'=== {start} to {s.index[-1]} ({len(s)} months)')
    s = s.assign(mix=0.43 * s.SPY + 0.57 * s.rf)
    for k, lab in (('strategy', 'chosen (vol timing)'), ('no timing', 'mom+lowvol, no timing'), ('universe_ew', 'equal-weighted universe'), ('SPY', 'SPY'), ('mix', '43% SPY + 57% T-bills')):
        print(f'  {lab:24s} {st(s[k], s.rf)}')
    ex, mx = s.strategy - s.rf, s.SPY - s.rf
    b, al = np.polyfit(mx, ex, 1); res = ex - b * mx
    print(f'  beta {b:.2f}, alpha {1200*al:.1f}%/yr, t {al/res.std()*np.sqrt(len(res)):.2f}')
    act = s.strategy - s.SPY
    print(f'  vs SPY: {100*act.mean()*12:.1f}%/yr; years beating SPY:', end=' ')
    y = (1 + s[['strategy', 'SPY']]).groupby(s.index.year).prod()
    print(f'{(y.strategy > y.SPY).sum()} of {len(y)}')
    for n in (36, 60):
        w = np.log1p(s[['strategy', 'SPY', 'mix']]).rolling(n).sum().dropna()
        print(f'  rolling {n}m: beat SPY {100*(w.strategy>w.SPY).mean():.0f}%, beat 43/57 mix {100*(w.strategy>w.mix).mean():.0f}%, positive {100*(w.strategy>0).mean():.0f}%')
    for lo, hi in (('2010', '2014'), ('2015', '2019'), ('2020', '2026')):
        q = s.loc[lo:hi]; ex, mx = q.strategy - q.rf, q.SPY - q.rf
        b, al = np.polyfit(mx, ex, 1); res = ex - b * mx
        print(f'    {lo}-{hi}: alpha {1200*al:5.1f}%/yr (t {al/res.std()*np.sqrt(len(res)):5.2f}); Sharpe strat {(ex.mean()/ex.std()*np.sqrt(12)):.2f} SPY {(mx.mean()/mx.std()*np.sqrt(12)):.2f}')
