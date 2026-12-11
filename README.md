# Testing published trading strategies out of sample (S&P 500, paper trading)

A small algorithmic trading system for US large caps, built from published asset-pricing research. Orders go to an Alpaca **paper** account; there is no live-money option in the code.

Code was written with AI assistance (Claude Code). This is a research tool, not investment advice.

## The strategy

| Part | Rule | Source |
|---|---|---|
| Which stocks | Rank the S&P 500 on 12-1 month momentum and on low 12-month volatility; hold the top 40 equally weighted; keep a held stock until it leaves the top 80 | Jegadeesh & Titman (1993); Ang et al. (2006); Novy-Marx & Velikov (2016) for the buffer |
| How much in stocks | Stock exposure = long-run median market volatility ÷ last month's market volatility, capped at 100%; the rest goes to T-bills (BIL) | Moreira & Muir (2017) |
| When | Last trading day of each month, on signals from the previous day's close | |
| How | Whole-share market-on-close orders, filled in the closing auction | |

Also tested and rejected on the selection period: residual momentum (Blitz, Huij & Martens 2011), 52-week high (George & Hwang 2004), industry momentum (Moskowitz & Grinblatt 1999), short-term reversal (Jegadeesh 1990), factor momentum (Ehsani & Linnainmaa 2022), and trend timing (Moskowitz, Ooi & Pedersen 2012).

## How it was chosen, and how it did

`backtest.py` picks the candidate with the highest Sharpe ratio on 2006–2017 only, then tests that one choice on 2018–2026. Costs are 10 bp per unit traded.

| | Selection 2006–2017 Sharpe | Holdout 2018–2026 Sharpe | Holdout return/yr | Holdout max drawdown |
|---|---|---|---|---|
| Chosen strategy | 1.15 | 0.46 | 7.6% | 14.7% |
| Equal-weighted universe | 0.90 | 0.80 | 16.4% | 23.8% |
| SPY | 0.58 | 0.71 | 13.7% | 23.9% |

**The choice did not hold up in the holdout**: it had smaller drawdowns but trailed both benchmarks. It runs on paper as a live out-of-sample test, not because it is expected to win. Full tables are in `results/`.

## Second attempt: chart CNN + cost-aware trading (A + B)

- **A:** the 20-day price-chart CNN of Jiang, Kelly & Xiu (2023, *JF*), trained once on 2003–2010 (`chart_cnn.py`, `cnn_train.py`; 5 networks, about 2 hours on an RTX 3080 Ti).
- **B:** partial trading toward the aim portfolio, after Gârleanu & Pedersen (2013) and Jensen, Kelly, Malamud & Pedersen (2024) (`cnn_backtest.py`).
- **Selection:** 10 variants (5-day, 20-day or mixed prediction; trade 100%, 50% or 25% of the way; weekly or monthly), chosen on 2011–2017 and tested once on 2018–2026.

Results:

- Inside its training years the CNN ranked stocks well: rank IC 0.049, t = 5.7.
- After training it did not: IC 0.000 in 2011–2017 and 0.010 (t = 1.8) in 2018–2026.
- The chosen variant (monthly, 20-day prediction) had a holdout Sharpe of 0.49, against 0.72 for SPY and 0.80 for the equal-weighted universe.
- Partial trading cut costs a lot for the weekly variants, raising their net Sharpe from 0.65 to 1.04. But there was little signal left to protect.

`trader_cnn.py` runs it live with the same safety checks; `results/cnn_*.csv` has the tables.

## Files

| File | What it does |
|---|---|
| `strategy.py` | Universe, prices (Yahoo Finance), all signals, timing rules and the target portfolio |
| `backtest.py` | Selection on 2006–2017, one holdout test on 2018–now; writes `results/` |
| `trader.py` | One rebalance: dry run by default, `--submit` sends orders to the paper account |
| `broker.py` | Dry-run broker and Alpaca paper client (market-on-close orders) |
| `chart_cnn.py` | Price-chart images and the CNN (Jiang, Kelly & Xiu 2023) |
| `cnn_train.py` | Download OHLCV, train 5 CNNs on 2003–2010, predict every stock-day after |
| `cnn_backtest.py` | Selection of the CNN + partial-trading variant on 2011–2017, one holdout test |
| `trader_cnn.py` | Live rebalance for the CNN strategy (dry run by default) |
| `analysis/` | Stability, post-crisis, risk-matched and short-term reversal studies; outputs in `results/analysis/` |
| `models/` | The 5 trained CNNs |
| `results/` | All result tables, monthly series and CNN predictions (`cnn_p5.parquet`, `cnn_p20.parquet`) |

## Data

Prices come from Yahoo Finance through `yfinance` and are not included, because Yahoo's terms do not allow redistribution. The scripts re-download them. `cache/sp500.csv` is the S&P 500 list used (from Wikipedia, December 2026). A re-download can differ slightly as Yahoo revises its history.

## Safety

- A file named `STOP` in this folder halts the trader.
- With `--submit`, it trades only on the last trading day of the month, once per month (`--force` overrides both).
- Refuses to trade if the account is blocked, the market is closed, it is past 15:40 New York time, orders are already open, prices are more than 5 days old, or fewer than 400 stocks have a score.
- Each stock is capped at 5% of equity and 2% is kept in cash. More than 120 orders aborts the run. Every order is written to `logs/`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # use a CUDA build of torch to train on a GPU
.\.venv\Scripts\python.exe backtest.py           # round 1; a few minutes on first run (downloads prices since 2003)
.\.venv\Scripts\python.exe cnn_train.py data     # round 2: OHLCV download
.\.venv\Scripts\python.exe cnn_train.py train    # about 2 hours on an RTX 3080 Ti
.\.venv\Scripts\python.exe cnn_train.py predict
.\.venv\Scripts\python.exe cnn_backtest.py
.\.venv\Scripts\python.exe trader.py             # dry run: shows the orders it would place
```

Create a free account at [alpaca.markets](https://alpaca.markets), open the **Paper Trading** dashboard, generate API keys, and store them yourself as user environment variables (open a new terminal afterwards):

```powershell
setx APCA_API_KEY_ID "your-paper-key-id"
setx APCA_API_SECRET_KEY "your-paper-secret"
```

Then, on the last trading day of a month, between the open and 15:40 New York time:

```powershell
.\.venv\Scripts\python.exe trader.py --submit
```

## Known limits

- **Survivorship bias.** The backtest uses today's S&P 500 members, which all survived; the bias is larger further back. Compare with the equal-weighted universe (same bias), not with SPY.
- **Price data only.** No value, profitability or quality signals; those need fundamental data.
- **Seven signal sets and three timing rules were compared**, so the selection-period winner is partly luck; the holdout is the honest number.
- **Yahoo Finance** is unofficial and occasionally returns gaps; the trader checks data age and coverage before trading.
