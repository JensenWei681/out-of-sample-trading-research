import numpy as np, pandas as pd
px = pd.read_parquet('cache/prices.parquet')
t = pd.read_csv('cache/sp500.csv').ticker
px = px.loc['2010-01-01':'2026-11-30']
st = px[[x for x in t if x in px.columns]]
spy = px['SPY']
def test(hold, n=40):
    # every `hold` days: rank on the past `hold`-day return as of yesterday's close, trade at today's close, hold `hold` days
    idx = st.index[::hold]
    p = st.loc[idx]; past = p.shift(1) / p.shift(2) - 1 if False else None
    lagged = st.shift(1)
    sig = (lagged / lagged.shift(hold) - 1).loc[idx]
    fwd = (st.shift(-hold) / st - 1).loc[idx]
    rows = []
    prev = set()
    for d in idx[1:-1]:
        s = sig.loc[d].dropna()
        if len(s) < 400: continue
        pick = set(s.nsmallest(n).index)
        r = fwd.loc[d, list(pick)].fillna(0).mean()
        turn = 1 - len(pick & prev) / n   # fraction of the book replaced (each side)
        rows.append((d, r, turn, fwd.loc[d].mean(), spy.shift(-hold).loc[d] / spy.loc[d] - 1))
        prev = pick
    df = pd.DataFrame(rows, columns=['d', 'gross', 'turn', 'ew', 'spy']).set_index('d')
    per_year = 252 / hold
    out = {}
    for name, r in [('gross', df.gross)] + [(f'net {c}bp/side', df.gross - 2 * c / 1e4 * df.turn) for c in (2, 5, 10, 20)] + [('EW universe', df.ew), ('SPY', df.spy)]:
        w = (1 + r).cumprod()
        out[name] = {'CAGR%': 100 * (w.iloc[-1] ** (per_year / len(r)) - 1), 'Sharpe': r.mean() / r.std() * np.sqrt(per_year),
                     'maxDD%': 100 * (1 - w / w.cummax()).max()}
    act = df.gross - df.ew
    print(f'--- hold {hold} days, buy {n} biggest losers; book replaced {100*df.turn.mean():.0f}% per rebalance, {per_year:.0f} rebalances/yr')
    print(f'    gross edge over EW universe: {100*act.mean()*per_year:.1f}%/yr, t {act.mean()/act.std()*np.sqrt(len(act)):.2f};'
          f' breakeven cost {1e4*act.mean()/(2*df.turn.mean()):.1f} bp per side')
    print(pd.DataFrame(out).T.round(2).to_string())
    by = (df.gross - df.ew).groupby(df.index.year).mean() * per_year * 100
    print('    gross edge over EW by year %:', ' '.join(f'{y}:{v:.0f}' for y, v in by.items()))
for h in (1, 5, 21):
    test(h)
