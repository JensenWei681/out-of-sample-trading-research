"""Monthly rebalance. Default is a dry run; --submit sends orders to the Alpaca PAPER account.

When:  the last trading day of each month, any time after the open and before 15:40 New York time
       (12:40 Pacific). Signals use the previous day's close; orders are market-on-close, so they fill at
       today's closing price, as in the backtest. --force rebalances on another day (e.g. the first run).
What:  the stocks and stock exposure from strategy.P; money not in stocks goes to BIL (T-bills), 2% stays cash.
How:   whole-share market-on-close orders; trades under max($100, 0.25% of equity) are skipped.

Safety checks: a file named STOP in this folder halts everything; at most one rebalance per month (--force
overrides); no open orders may exist; the account must not be blocked and the market must be open; prices must be
recent and cover most of the universe; per-stock and total exposure are capped; every order is logged."""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from broker import AlpacaPaper, DryRun
from strategy import P, ROOT, prices, schedule, scores_at, sp500_table, target

STATE, LOGS = ROOT / 'state.json', ROOT / 'logs'
MAX_ORDERS = 120
MIN_SCORED = 400          # refuse to trade if fewer stocks have a score
MAX_PRICE_AGE_DAYS = 5
CUTOFF = (15, 40)         # New York time; Alpaca stops accepting market-on-close orders at 15:50


def log(msg):
    print(f'{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submit', action='store_true', help='send orders to the Alpaca paper account')
    ap.add_argument('--force', action='store_true', help='rebalance even if today is not the scheduled day or this month is done')
    a = ap.parse_args()

    if (ROOT / 'STOP').exists():
        raise SystemExit('STOP file present: trading halted. Delete it to resume.')
    broker = AlpacaPaper() if a.submit else DryRun()
    clock = broker.clock()
    now, today = clock['now'], clock['now'].date()
    month = today.strftime('%Y-%m')
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if a.submit and not a.force:
        if state.get('last_rebalance') == month:
            raise SystemExit(f'Already rebalanced in {month}. Use --force to do it again.')
        if not broker.last_trading_day_of_month(today):
            raise SystemExit(f'{today} is not the last trading day of the month; nothing to do (use --force to rebalance anyway).')

    acct = broker.account()
    log(f'{broker.name}: equity ${acct["equity"]:,.0f}, cash ${acct["cash"]:,.0f}, buying power ${acct["buying_power"]:,.0f}')
    if acct['blocked']:
        raise SystemExit('Account is blocked from trading.')
    if not clock['is_open']:
        raise SystemExit('Market is closed. Run on a trading day between the open and 15:40 New York time.')
    if a.submit and (now.hour, now.minute) >= CUTOFF:
        raise SystemExit(f'It is {now:%H:%M} in New York, too close to the 15:50 market-on-close cutoff.')
    if broker.open_orders():
        raise SystemExit('There are open orders already; check the account before rebalancing.')

    # prices up to yesterday's close only; today's partial bar is dropped
    table = sp500_table()
    px = prices(table.ticker.tolist(), max_age_hours=1)
    px = px[px.index.date < today]
    age = (pd.Timestamp(today) - px.index[-1]).days
    if age > MAX_PRICE_AGE_DAYS:
        raise SystemExit(f'Latest price is {age} days old; refusing to trade on stale data.')
    stocks = px[[t for t in table.ticker if t in px.columns]]

    # signal dates: the usual month-end schedule for past months, plus yesterday for today's rebalance
    reb, sig = schedule(px.index)
    past = reb.to_period('M') < pd.Timestamp(today).to_period('M')
    reb, sig = reb[past], sig[past]
    fwd = stocks.reindex(reb).pct_change(fill_method=None).shift(-1)
    fwd.index = sig
    sig_all = sig.append(px.index[-1:]).unique()
    score, expo, _ = scores_at(stocks, px['SPY'], px['^IRX'], table.set_index('ticker').sector, sig_all, fwd.reindex(sig_all))
    score, e = score.iloc[-1], float(expo.iloc[-1])
    if score.notna().sum() < MIN_SCORED:
        raise SystemExit(f'Only {score.notna().sum()} stocks have a score (need {MIN_SCORED}); data problem?')

    held = broker.positions()
    w = target(score, [s for s in held if s != 'BIL'], e)
    assert w.sum() <= 1 - P.cash_buffer + 1e-9 and w.max() <= P.max_weight + 1e-9
    w['BIL'] = (1 - P.cash_buffer) - w.sum()
    equity = acct['equity']
    log(f'Signals as of {px.index[-1]:%Y-%m-%d}. Stock exposure {100 * e:.0f}% (volatility timing); '
        f'{len(w) - 1} stocks at {100 * w.iloc[0]:.2f}% each, BIL {100 * w["BIL"]:.1f}%; '
        f'keeping {len(set(w.index) & set(held))} of {len(held)} positions')

    min_trade = max(100.0, 0.0025 * equity)
    last = px.iloc[-1]
    plan = []
    for sym in sorted(set(held) | set(w.index)):
        h = held.get(sym, {'qty': 0.0, 'value': 0.0, 'price': np.nan})
        price = h['price'] if h['qty'] else last.get(sym, np.nan)
        goal = w.get(sym, 0.0) * equity
        if sym not in w.index and h['qty'] > 0:
            plan.append((sym, 'sell', h['qty'], h['value']))          # exit the whole position
        elif abs(goal - h['value']) >= min_trade and np.isfinite(price) and price > 0:
            qty = int(abs(goal - h['value']) // price)
            if qty:
                plan.append((sym, 'buy' if goal > h['value'] else 'sell', qty, qty * price))
    if len(plan) > MAX_ORDERS:
        raise SystemExit(f'{len(plan)} orders planned, more than the limit of {MAX_ORDERS}; check the data.')

    LOGS.mkdir(exist_ok=True)
    rows = []
    for sym, side, qty, value in sorted(plan, key=lambda o: o[1] != 'sell'):   # sells first
        try:
            oid, status = broker.order(sym, side, qty), 'sent' if a.submit else 'planned'
        except Exception as ex:  # one failed symbol should not stop the rest; it is logged
            oid, status = '', f'error: {ex}'
        rows.append({'time': datetime.now().isoformat(timespec='seconds'), 'symbol': sym, 'side': side, 'qty': qty,
                     'approx_value': round(value, 2), 'target_weight': round(float(w.get(sym, 0.0)), 4),
                     'score': round(float(score.get(sym, np.nan)), 4), 'status': status, 'order_id': oid})
    out = pd.DataFrame(rows)
    f = LOGS / f'{datetime.now():%Y-%m-%d_%H%M%S}_{"paper" if a.submit else "dryrun"}.csv'
    out.to_csv(f, index=False)
    errors = int(out.status.str.startswith('error').sum()) if len(out) else 0
    buys = sum(v for _, s, _, v in plan if s == 'buy')
    sells = sum(v for _, s, _, v in plan if s == 'sell')
    log(f'{len(out)} market-on-close orders {"sent" if a.submit else "planned"} ({errors} errors); '
        f'buys ~${buys:,.0f}, sells ~${sells:,.0f}. Log: {f.name}')
    if errors:
        print(out[out.status.str.startswith('error')][['symbol', 'side', 'qty', 'status']].to_string(index=False))
    if a.submit:
        STATE.write_text(json.dumps({'last_rebalance': month, 'orders': len(out), 'errors': errors,
                                     'stock_exposure': round(e, 3)}, indent=2))


if __name__ == '__main__':
    main()
