"""Live rebalance for the A + B strategy (chart CNN + partial trading). Default is a dry run; --submit sends
market-on-close orders to the Alpaca PAPER account.

Settings below come from cnn_backtest.py (chosen on 2011-2017, tested once on 2018-now).
When: weekly strategies trade on the last trading day of each week, monthly ones on the last trading day of the
month, between the open and 15:40 New York time. Images end at the previous close; fills are at today's close.

Safety checks: STOP file; once per period (--force overrides, also for an off-schedule day); no open orders;
account not blocked; market open; recent prices for most of the universe; every order logged."""
import argparse
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch

from broker import AlpacaPaper, DryRun
from chart_cnn import images, predict
from cnn_train import load_models
from strategy import ROOT, sp500_table

FREQ, A, S = 'M', 0.0, 1.0          # chosen in cnn_backtest.py: monthly, 20-day prediction, full rebalance
N_HOLD, INVEST, DUST = 40, 0.98, 0.002
STATE, LOGS = ROOT / 'state_cnn.json', ROOT / 'logs'
MAX_ORDERS, MIN_SCORED, MAX_PRICE_AGE_DAYS, CUTOFF = 150, 400, 5, (15, 40)


def log(msg):
    print(f'{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}', flush=True)


def period_key(day):
    return f'{day.isocalendar().year}-W{day.isocalendar().week:02d}' if FREQ == 'W' else day.strftime('%Y-%m')


def scheduled(broker, day):
    if not isinstance(broker, AlpacaPaper):
        return True
    from alpaca.trading.requests import GetCalendarRequest
    cal = [c.date for c in broker.c.get_calendar(GetCalendarRequest(start=day, end=day + timedelta(days=10)))]
    if not cal or cal[0] != day or len(cal) < 2:
        return False
    nxt = cal[1]
    return nxt.isocalendar()[:2] != day.isocalendar()[:2] if FREQ == 'W' else nxt.month != day.month


def recent_ohlcv(tickers, today):
    import yfinance as yf
    raw = yf.download(tickers, start=(pd.Timestamp(today) - pd.Timedelta(days=120)).date(), auto_adjust=True,
                      progress=False, threads=True)
    raw = raw[raw.index.date < today]          # drop today's partial bar
    return {f: raw[f].reindex(columns=tickers) for f in ('Open', 'High', 'Low', 'Close', 'Volume')}


def cnn_scores(d):
    ms = load_models(torch.device('cpu'))
    if len(ms) != 5:
        raise SystemExit(f'Expected 5 trained models in models/, found {len(ms)}.')
    n = len(d['Close'])
    p = pd.DataFrame(np.nan, index=d['Close'].columns, columns=['p5', 'p20'])
    imgs, names = [], []
    for t in d['Close'].columns:
        arr = [d[f][t].to_numpy(dtype=float) for f in ('Open', 'High', 'Low', 'Close', 'Volume')]
        img, ok = images(*arr, np.array([n - 1]))
        if ok[0]:
            imgs.append(img[0]); names.append(t)
    pr = predict(ms, np.stack(imgs), torch.device('cpu'), batch=256)
    p.loc[names, ['p5', 'p20']] = pr
    return (A * p.p5.rank(pct=True) + (1 - A) * p.p20.rank(pct=True)).dropna(), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submit', action='store_true', help='send orders to the Alpaca paper account')
    ap.add_argument('--force', action='store_true', help='rebalance even if not scheduled today or already done this period')
    a = ap.parse_args()

    if (ROOT / 'STOP').exists():
        raise SystemExit('STOP file present: trading halted. Delete it to resume.')
    broker = AlpacaPaper() if a.submit else DryRun()
    clock = broker.clock()
    now, today = clock['now'], clock['now'].date()
    key = period_key(today)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if a.submit and not a.force:
        if state.get('last_period') == key:
            raise SystemExit(f'Already rebalanced in {key}. Use --force to do it again.')
        if not scheduled(broker, today):
            raise SystemExit(f'{today} is not a scheduled rebalance day ({"last trading day of the week" if FREQ == "W" else "last trading day of the month"}).')
    acct = broker.account()
    log(f'{broker.name}: equity ${acct["equity"]:,.0f}, cash ${acct["cash"]:,.0f}')
    if acct['blocked']:
        raise SystemExit('Account is blocked from trading.')
    if not clock['is_open']:
        raise SystemExit('Market is closed. Run on a trading day between the open and 15:40 New York time.')
    if a.submit and (now.hour, now.minute) >= CUTOFF:
        raise SystemExit(f'It is {now:%H:%M} in New York, too close to the 15:50 market-on-close cutoff.')
    if broker.open_orders():
        raise SystemExit('There are open orders already; check the account before rebalancing.')

    tickers = sp500_table().ticker.tolist()
    d = recent_ohlcv(tickers, today)
    age = (pd.Timestamp(today) - d['Close'].index[-1]).days
    if age > MAX_PRICE_AGE_DAYS:
        raise SystemExit(f'Latest price is {age} days old; refusing to trade on stale data.')
    score, p = cnn_scores(d)
    if len(score) < MIN_SCORED:
        raise SystemExit(f'Only {len(score)} stocks have an image (need {MIN_SCORED}); data problem?')

    equity = acct['equity']
    held = broker.positions()
    w = pd.Series({s: h['value'] / equity for s, h in held.items()}, dtype=float)
    aim = pd.Series(INVEST / N_HOLD, index=score.nlargest(N_HOLD).index)
    new = w.add(S * aim.sub(w, fill_value=0), fill_value=0)
    new[(new < DUST) & ~new.index.isin(aim.index)] = 0
    assert new.sum() <= INVEST + 0.02 and new.max() <= 0.06
    log(f'Images end {d["Close"].index[-1]:%Y-%m-%d}. Aim: top {N_HOLD} by CNN score; moving {100 * S:.0f}% of the way; '
        f'{int((new > 0).sum())} positions after trading')

    last = d['Close'].iloc[-1]
    min_trade = max(100.0, 0.0025 * equity)
    plan = []
    for sym in sorted(set(held) | set(new.index)):
        h = held.get(sym, {'qty': 0.0, 'value': 0.0, 'price': np.nan})
        goal = new.get(sym, 0.0) * equity
        price = h['price'] if h['qty'] else last.get(sym, np.nan)
        if goal == 0 and h['qty'] > 0:
            plan.append((sym, 'sell', h['qty'], h['value']))
        elif abs(goal - h['value']) >= min_trade and np.isfinite(price) and price > 0:
            qty = int(abs(goal - h['value']) // price)
            if qty:
                plan.append((sym, 'buy' if goal > h['value'] else 'sell', qty, qty * price))
    if len(plan) > MAX_ORDERS:
        raise SystemExit(f'{len(plan)} orders planned, more than the limit of {MAX_ORDERS}; check the data.')

    LOGS.mkdir(exist_ok=True)
    rows = []
    for sym, side, qty, value in sorted(plan, key=lambda o: o[1] != 'sell'):
        try:
            oid, status = broker.order(sym, side, qty), 'sent' if a.submit else 'planned'
        except Exception as ex:
            oid, status = '', f'error: {ex}'
        rows.append({'time': datetime.now().isoformat(timespec='seconds'), 'symbol': sym, 'side': side, 'qty': qty,
                     'approx_value': round(value, 2), 'target_weight': round(float(new.get(sym, 0.0)), 4),
                     'p5': round(float(p.p5.get(sym, np.nan)), 4), 'p20': round(float(p.p20.get(sym, np.nan)), 4),
                     'status': status, 'order_id': oid})
    out = pd.DataFrame(rows)
    f = LOGS / f'{datetime.now():%Y-%m-%d_%H%M%S}_cnn_{"paper" if a.submit else "dryrun"}.csv'
    out.to_csv(f, index=False)
    errors = int(out.status.str.startswith('error').sum()) if len(out) else 0
    log(f'{len(out)} market-on-close orders {"sent" if a.submit else "planned"} ({errors} errors); '
        f'buys ~${sum(v for _, s_, _, v in plan if s_ == "buy"):,.0f}, sells ~${sum(v for _, s_, _, v in plan if s_ == "sell"):,.0f}. Log: {f.name}')
    if errors:
        print(out[out.status.str.startswith('error')][['symbol', 'side', 'qty', 'status']].to_string(index=False))
    if a.submit:
        STATE.write_text(json.dumps({'last_period': key, 'orders': len(out), 'errors': errors}, indent=2))


if __name__ == '__main__':
    main()
