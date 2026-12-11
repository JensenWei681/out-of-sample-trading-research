"""Train the chart CNN once on 2003-2010 (as the paper trains once on its first 7 years) and predict every stock-day after.

  python cnn_train.py data      download daily open/high/low/close/volume since 2003 -> cache/ohlcv_*.parquet
  python cnn_train.py sample    save a few example images to results/cnn_examples.png
  python cnn_train.py train     5 networks, 70/30 random train/validation split, early stopping (patience 2)
  python cnn_train.py predict   ensemble probabilities for every stock-day from 2010-12 on -> results/cnn_p5.parquet, cnn_p20.parquet

Labels: the image ends at day t (the signal day); trades happen at the close of t+1, so the label is the sign of the
return from close t+1 to close t+1+h, h = 5 or 20 trading days. Training uses only labels that end before 2011."""
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from chart_cnn import Net, images, predict

from pathlib import Path
ROOT = Path(__file__).resolve().parent
CACHE, MODELS, RESULTS = ROOT / 'cache', ROOT / 'models', ROOT / 'results'
FIELDS = ('Open', 'High', 'Low', 'Close', 'Volume')
TRAIN_END = pd.Timestamp('2011-01-01')   # every training label ends before this date
PRED_START = pd.Timestamp('2010-12-01')
N_MODELS, LR, BATCH, PATIENCE, MAX_EPOCHS = 5, 1e-5, 128, 2, 20


def tickers():
    return pd.read_csv(CACHE / 'sp500.csv').ticker.tolist()


def download():
    import yfinance as yf
    t = tickers()
    raw = yf.download(t, start='2003-01-01', auto_adjust=True, progress=False, threads=True)
    for f in FIELDS:
        raw[f].dropna(how='all').to_parquet(CACHE / f'ohlcv_{f.lower()}.parquet')
    print('saved', raw['Close'].shape)


def load():
    d = {f: pd.read_parquet(CACHE / f'ohlcv_{f.lower()}.parquet') for f in FIELDS}
    idx = d['Close'].index
    cols = [c for c in tickers() if c in d['Close'].columns]
    return {f: d[f].reindex(index=idx, columns=cols) for f in FIELDS}


def stock_arrays(d, j):
    return [d[f].iloc[:, j].to_numpy(dtype=float) for f in FIELDS]


def labels(c, ends, h):
    out = np.full(len(ends), np.nan)
    ok = ends + 1 + h < len(c)
    out[ok] = c[ends[ok] + 1 + h] / c[ends[ok] + 1] - 1
    return out


def build_train(d):
    idx = d['Close'].index
    last_end = np.searchsorted(idx, TRAIN_END) - 1 - 21        # label for h=20 ends at t+21 < TRAIN_END
    X, Y = [], []
    for j in range(d['Close'].shape[1]):
        o, h, l, c, v = stock_arrays(d, j)
        ends = np.arange(2 * 20, last_end + 1)
        img, ok = images(o, h, l, c, v, ends)
        y = np.stack([labels(c, ends, 5), labels(c, ends, 20)], 1)
        ok &= np.isfinite(y).all(1)
        X.append(img[ok]); Y.append((y[ok] > 0).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def train():
    torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    X, Y = build_train(load())
    print(f'{len(X):,} training images ({X.nbytes / 1e9:.1f} GB), share up: 5-day {Y[:, 0].mean():.3f}, 20-day {Y[:, 1].mean():.3f}; built in {time.time() - t0:.0f}s', flush=True)
    MODELS.mkdir(exist_ok=True)
    lossf = nn.BCEWithLogitsLoss()
    for k in range(N_MODELS):
        rng = np.random.default_rng(k)
        torch.manual_seed(k)
        perm = rng.permutation(len(X))
        tr, va = perm[:int(0.7 * len(X))], perm[int(0.7 * len(X)):]
        net = Net().to(dev).to(memory_format=torch.channels_last)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
        best, bad, best_state = np.inf, 0, None
        for ep in range(MAX_EPOCHS):
            net.train()
            rng.shuffle(tr)
            for i in range(0, len(tr), BATCH):
                b = np.sort(tr[i:i + BATCH])
                x, y = torch.from_numpy(X[b]).to(dev, non_blocking=True), torch.from_numpy(Y[b]).to(dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                    loss = lossf(net(x).float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            net.eval()
            vl, acc, n = 0.0, np.zeros(2), 0
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                for i in range(0, len(va), 4096):
                    b = np.sort(va[i:i + 4096])
                    x, y = torch.from_numpy(X[b]).to(dev), torch.from_numpy(Y[b]).to(dev)
                    z = net(x).float()
                    vl += lossf(z, y).item() * len(b)
                    acc += ((z > 0).float() == y).float().sum(0).cpu().numpy()
                    n += len(b)
            vl /= n
            print(f'model {k} epoch {ep}: val loss {vl:.5f}, accuracy 5d {acc[0] / n:.4f} 20d {acc[1] / n:.4f}  ({time.time() - t0:.0f}s)', flush=True)
            if vl < best - 1e-5:
                best, bad, best_state = vl, 0, {n_: p.detach().clone() for n_, p in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        torch.save(best_state, MODELS / f'cnn_{k}.pt')
        print(f'model {k} saved, best val loss {best:.5f}', flush=True)


def load_models(dev):
    ms = []
    for f in sorted(MODELS.glob('cnn_*.pt')):
        m = Net().to(dev)
        m.load_state_dict(torch.load(f, map_location=dev))
        ms.append(m.eval())
    return ms


def predict_all():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = load()
    models = load_models(dev)
    idx = d['Close'].index
    start = max(np.searchsorted(idx, PRED_START), 40)
    p5 = np.full((len(idx), d['Close'].shape[1]), np.nan, np.float32)
    p20 = p5.copy()
    t0 = time.time()
    for j in range(d['Close'].shape[1]):
        o, h, l, c, v = stock_arrays(d, j)
        ends = np.arange(start, len(idx))
        img, ok = images(o, h, l, c, v, ends)
        if ok.any():
            pr = predict(models, img[ok], dev)
            p5[ends[ok], j], p20[ends[ok], j] = pr[:, 0], pr[:, 1]
        if j % 100 == 0:
            print(f'{j} stocks, {time.time() - t0:.0f}s', flush=True)
    cols = d['Close'].columns
    pd.DataFrame(p5, index=idx, columns=cols).iloc[start:].to_parquet(RESULTS / 'cnn_p5.parquet')
    pd.DataFrame(p20, index=idx, columns=cols).iloc[start:].to_parquet(RESULTS / 'cnn_p20.parquet')
    print('saved predictions', time.time() - t0)


def sample():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = load()
    fig, ax = plt.subplots(2, 4, figsize=(12, 5))
    cols = list(d['Close'].columns)
    for a, (t, day) in zip(ax.flat, [('AAPL', '2008-10-15'), ('AAPL', '2020-03-20'), ('MSFT', '2015-06-30'), ('JPM', '2009-03-10'),
                                      ('XOM', '2014-12-15'), ('NVDA', '2023-05-31'), ('KO', '2019-08-30'), ('TSLA', '2021-01-29')]):
        if t not in cols:
            continue
        o, h, l, c, v = stock_arrays(d, cols.index(t))
        e = np.searchsorted(d['Close'].index, pd.Timestamp(day))
        img, ok = images(o, h, l, c, v, np.array([e]))
        a.imshow(img[0], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        a.set_title(f'{t} to {day}', fontsize=9)
        a.axis('off')
    fig.tight_layout()
    fig.savefig(RESULTS / 'cnn_examples.png', dpi=110)
    print('saved', RESULTS / 'cnn_examples.png')


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    {'data': download, 'sample': sample, 'train': train, 'predict': predict_all}[sys.argv[1]]()
