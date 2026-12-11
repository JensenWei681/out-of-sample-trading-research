import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from cnn_train import load, stock_arrays, load_models
from chart_cnn import images, predict
dev = torch.device('cuda'); ms = load_models(dev); d = load()
idx = d['Close'].index; cols = d['Close'].columns
lo, hi = np.searchsorted(idx, pd.Timestamp('2009-01-01')), np.searchsorted(idx, pd.Timestamp('2010-11-01'))
P = np.full((hi - lo, len(cols)), np.nan)
for j in range(len(cols)):
    o,h,l,c,v = stock_arrays(d, j); ends = np.arange(lo, hi)
    img, ok = images(o,h,l,c,v, ends)
    if ok.any(): P[ok.nonzero()[0], j] = predict(ms, img[ok], dev)[:, 0]
p = pd.DataFrame(P, index=idx[lo:hi], columns=cols)
C = d['Close']
f5 = (C.shift(-6) / C.shift(-1) - 1).loc[p.index]      # close t+1 -> t+6, the training label
r20 = (C / C.shift(20) - 1).loc[p.index]; vol = C.pct_change(fill_method=None).rolling(20).std().loc[p.index]
ic = [p.loc[t].corr(f5.loc[t], method='spearman') for t in p.index[::5]]
print('IN-SAMPLE 2009-2010 weekly IC 5d: %.4f  t %.2f' % (np.nanmean(ic), np.nanmean(ic)/np.nanstd(ic)*np.sqrt(len(ic))))
q = pd.read_parquet('results/cnn_p5.parquet')
Cq = C.loc[q.index]
r20q = (C / C.shift(20) - 1).loc[q.index]; volq = C.pct_change(fill_method=None).rolling(20).std().loc[q.index]
for name, x in (('past 20d return', r20q), ('20d volatility', volq)):
    cc = [q.loc[t].corr(x.loc[t], method='spearman') for t in q.index[::20]]
    print(f'OUT-OF-SAMPLE corr of p5 with {name}: {np.nanmean(cc):+.3f}')
