import numpy as np, pandas as pd
c = pd.read_csv('results/chosen_monthly.csv', index_col=0); c.index = pd.PeriodIndex(c.index, freq='M')
mix = 0.43 * c.SPY + 0.57 * c.rf
for lo, hi in (('2004', '2026'), ('2004', '2017'), ('2018', '2026')):
    s, m = c.loc[lo:hi], mix.loc[lo:hi]
    ex, mx = s.strategy - s.rf, s.SPY - s.rf
    b, al = np.polyfit(mx, ex, 1)
    res = ex - b * mx
    print(f'{lo}-{hi}: strategy CAGR {100*((1+s.strategy).prod()**(12/len(s))-1):.1f}%  43/57 mix CAGR {100*((1+m).prod()**(12/len(s))-1):.1f}%  '
          f'alpha {1200*al:.1f}%/yr  t {al/res.std()*np.sqrt(len(res)):.2f}  Sharpe mix {(m-s.rf).mean()/(m-s.rf).std()*np.sqrt(12):.2f}')
