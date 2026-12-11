"""Order execution. Paper trading only: the Alpaca client is always created with paper=True, and there is no live option.

Keys are read from the environment variables APCA_API_KEY_ID and APCA_API_SECRET_KEY. Never put them in a file.
Orders are whole-share market-on-close orders (time in force 'cls'): they fill in the closing auction at the
closing price, which is the price the backtest assumes. Alpaca accepts them until 15:50 New York time."""
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')


class DryRun:
    """Pretends to be an empty account that is open now; logs orders instead of sending them."""
    name = 'dry run (no orders sent)'

    def __init__(self, equity=100_000.0):
        self.equity = equity

    def account(self):
        return {'equity': self.equity, 'cash': self.equity, 'buying_power': self.equity, 'blocked': False}

    def positions(self):
        return {}

    def open_orders(self):
        return 0

    def clock(self):
        return {'is_open': True, 'now': datetime.now(NY)}

    def last_trading_day_of_month(self, day):
        return True

    def order(self, symbol, side, qty):
        return 'dry-run'


class AlpacaPaper:
    name = 'Alpaca paper account'

    def __init__(self):
        from alpaca.trading.client import TradingClient
        key, secret = os.environ.get('APCA_API_KEY_ID'), os.environ.get('APCA_API_SECRET_KEY')
        if not key or not secret:
            raise SystemExit('Set APCA_API_KEY_ID and APCA_API_SECRET_KEY (Alpaca PAPER keys) as environment variables first.')
        self.c = TradingClient(key, secret, paper=True)

    def account(self):
        a = self.c.get_account()
        return {'equity': float(a.equity), 'cash': float(a.cash), 'buying_power': float(a.buying_power),
                'blocked': bool(a.trading_blocked or a.account_blocked)}

    def positions(self):
        """{symbol: {'qty', 'value', 'price'}} with Yahoo-style symbols ('-' instead of '.')."""
        return {p.symbol.replace('.', '-'): {'qty': float(p.qty), 'value': float(p.market_value), 'price': float(p.current_price)}
                for p in self.c.get_all_positions()}

    def open_orders(self):
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        return len(self.c.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN)))

    def clock(self):
        k = self.c.get_clock()
        return {'is_open': bool(k.is_open), 'now': k.timestamp.astimezone(NY)}

    def last_trading_day_of_month(self, day: date):
        """True if day is a trading day and the next trading day falls in a later month."""
        from alpaca.trading.requests import GetCalendarRequest
        cal = [c.date for c in self.c.get_calendar(GetCalendarRequest(start=day, end=day + timedelta(days=10)))]
        return bool(cal) and cal[0] == day and len(cal) > 1 and cal[1].month != day.month

    def order(self, symbol, side, qty):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        req = MarketOrderRequest(symbol=symbol.replace('-', '.'), qty=int(qty),
                                 side=OrderSide.BUY if side == 'buy' else OrderSide.SELL, time_in_force=TimeInForce.CLS)
        return str(self.c.submit_order(req).id)
