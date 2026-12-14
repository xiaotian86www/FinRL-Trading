"""Deterministic, long-only order execution for :class:`BTCPositionEnv`.

The policy still emits a target BTC weight.  This module is the thin execution
layer between that weight and the accounting book:

    target weight -> entry limit / reduce market / protective stop -> fills

Phase 1 deliberately makes conservative, explicit assumptions:

* decisions at bar t are executed on bar t+1 only;
* orders are never partially filled by the venue; cash and position are hard
  caps, so a gap can shrink the affordable quantity;
* OHLC bars cannot reveal the intrabar path, so stop-loss is checked before
  entries and a gap through a trigger fills at the open;
* a resting limit order earns the maker fee, a market/stop order pays the taker
  fee, and a limit order that gaps through its price pays the taker fee.

No exchange connection, order book or latency model is implied.
"""
from __future__ import annotations

from dataclasses import dataclass, field

EPS = 1e-12


@dataclass
class ExecutionConfig:
    """Fees and Phase-1 order rules (all prices are fractions, bps are bp)."""

    maker_fee: float = 0.001
    taker_fee: float = 0.001
    entry_order_type: str = "limit"  # "limit" (maker-first) or "market"
    slippage_bps: float = 0.0
    limit_offset_bps: float = 10.0
    stop_loss_pct: float = 0.0
    order_ttl: int = 4
    fill_buffer_bps: float = 0.0
    order_refresh_threshold: float = 0.02

    def __post_init__(self) -> None:
        for name in ("maker_fee", "taker_fee"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 0.1:
                raise ValueError(f"{name} must be in [0, 0.1), got {value}")
        if self.entry_order_type not in ("limit", "market"):
            raise ValueError("entry_order_type must be 'limit' or 'market'")
        if self.slippage_bps < 0.0:
            raise ValueError("slippage_bps must be >= 0")
        if self.limit_offset_bps < 0.0:
            raise ValueError("limit_offset_bps must be >= 0")
        if not 0.0 <= self.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0, 1)")
        if int(self.order_ttl) < 1:
            raise ValueError("order_ttl must be >= 1")
        if self.fill_buffer_bps < 0.0:
            raise ValueError("fill_buffer_bps must be >= 0")
        if not 0.0 <= self.order_refresh_threshold < 1.0:
            raise ValueError("order_refresh_threshold must be in [0, 1)")


@dataclass
class Order:
    """A single resting or immediately marketable order."""

    side: str  # "buy" | "sell"
    kind: str  # "market" | "limit" | "stop"
    qty: float
    limit_price: float | None = None
    stop_price: float | None = None
    tag: str = "entry"  # "entry" | "exit" | "stop"
    ttl: int = 0
    age: int = 0


@dataclass
class Fill:
    side: str
    price: float
    qty: float
    fee: float
    maker: bool
    tag: str


@dataclass
class OrderEngine:
    """Translate target weights into orders and match them against one OHLC bar."""

    config: ExecutionConfig = field(default_factory=ExecutionConfig)
    orders: list[Order] = field(default_factory=list)
    _last_target: float | None = None

    def reset(self) -> None:
        self.orders.clear()
        self._last_target = None

    # -------------------------------------------------------------- order intent
    def on_decision(
        self,
        target_weight: float,
        price: float,
        equity: float,
        btc_qty: float,
        avg_entry: float,
        cash: float,
    ) -> None:
        """Create the orders implied by a new target weight.

        Entry is a limit order below the decision close.  Any reduction is a
        market order, because the strategy's stated exit rule is fast risk
        reduction rather than waiting for a better price.  A full exit also
        cancels the protective stop so the same position cannot be sold twice.
        """
        if price <= 0.0 or equity <= 0.0:
            return
        target = min(max(float(target_weight), 0.0), 1.0)
        current = btc_qty * price / equity

        if target <= EPS:
            self._cancel("entry")
            self._cancel("exit")
            self._cancel("stop")
            if btc_qty > EPS:
                self._place(Order("sell", "market", btc_qty, tag="exit"))
            self._last_target = target
            return

        if target < current - EPS:
            self._cancel("entry")
            self._cancel("exit")
            self._cancel("stop")
            qty = min(btc_qty, (current - target) * equity / price)
            if qty > EPS:
                self._place(Order("sell", "market", qty, tag="exit"))
            self._last_target = target
            return

        # Increase (or hold) the position.  A target increase is filled with a
        # resting buy limit; an unchanged target keeps the existing order so it
        # is not cancelled and re-placed on every bar.
        self._cancel("exit")
        target_qty = target * equity / price
        delta_qty = target_qty - btc_qty
        if delta_qty > EPS:
            refresh = (
                self._last_target is None
                or abs(target - self._last_target) > self.config.order_refresh_threshold
            )
            if self.config.entry_order_type == "market":
                self._cancel("entry")
                fee_mult = 1.0 + self.config.taker_fee
                qty = delta_qty / fee_mult
                qty = min(qty, cash / (price * fee_mult))
                if qty > EPS:
                    self._place(Order("buy", "market", qty, tag="entry"))
            elif self._entry_order() is None or refresh:
                self._cancel("entry")
                limit_price = price * (1.0 - self.config.limit_offset_bps / 10_000.0)
                if limit_price > 0.0:
                    fee_mult = 1.0 + self.config.maker_fee
                    qty = delta_qty / fee_mult
                    qty = min(qty, cash / (limit_price * fee_mult))
                    if qty > EPS:
                        self._place(
                            Order(
                                "buy",
                                "limit",
                                qty,
                                limit_price=limit_price,
                                tag="entry",
                                ttl=self.config.order_ttl,
                            )
                        )
        else:
            self._cancel("entry")
        self._last_target = target

    def sync_stop(self, btc_qty: float, avg_entry: float) -> None:
        """Keep exactly one protective stop for the current long position."""
        if self.config.stop_loss_pct <= 0.0 or btc_qty <= EPS or avg_entry <= 0.0:
            self._cancel("stop")
            return
        stop_price = avg_entry * (1.0 - self.config.stop_loss_pct)
        existing = self._stop_order()
        if (
            existing is not None
            and existing.stop_price is not None
            and abs(existing.stop_price - stop_price) <= 1e-9
            and abs(existing.qty - btc_qty) <= 1e-9
        ):
            return
        self._cancel("stop")
        self._place(Order("sell", "stop", btc_qty, stop_price=stop_price, tag="stop"))

    # -------------------------------------------------------------- matching
    def on_bar(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        btc_qty: float = 0.0,
        cash: float = 0.0,
    ) -> list[Fill]:
        """Match pending orders against one bar.

        Stops are processed first (the conservative assumption when a bar
        touches both a stop and an entry).  A gap through any trigger executes
        at the open, which is the only price we can defend from OHLC data.
        """
        fills: list[Fill] = []
        available_qty = max(float(btc_qty), 0.0)
        available_cash = max(float(cash), 0.0)
        slip = self.config.slippage_bps / 10_000.0

        # 1) Protective stop first.  If it fills, the position is flat and every
        # other order for that position is cancelled.
        for order in list(self.orders):
            if order.kind != "stop" or order.stop_price is None:
                continue
            if low > order.stop_price + EPS:
                continue
            price = open_ if open_ <= order.stop_price else order.stop_price
            price *= 1.0 - slip
            qty = min(order.qty, available_qty)
            if qty <= EPS:
                continue
            fee = qty * price * self.config.taker_fee
            fills.append(Fill("sell", price, qty, fee, False, order.tag))
            available_qty -= qty
            available_cash += qty * price - fee
            self.orders.clear()
            return fills

        # 2) Market orders (risk reduction and full exits) at the next open.
        for order in list(self.orders):
            if order.kind != "market":
                continue
            if order.side == "buy":
                price = open_ * (1.0 + slip)
                max_qty = available_cash / (price * (1.0 + self.config.taker_fee))
                qty = min(order.qty, max_qty)
            else:
                price = open_ * (1.0 - slip)
                qty = min(order.qty, available_qty)
            if qty <= EPS:
                continue
            fee = qty * price * self.config.taker_fee
            fills.append(Fill(order.side, price, qty, fee, False, order.tag))
            self.orders.remove(order)
            if order.side == "buy":
                available_cash -= qty * price + fee
            else:
                available_qty -= qty
                available_cash += qty * price - fee

        # 3) Resting limit orders.  A gap through the limit is marketable at the
        # open (taker); otherwise the limit price is the fill price (maker).
        buffer = self.config.fill_buffer_bps / 10_000.0
        for order in list(self.orders):
            if order.kind != "limit" or order.limit_price is None:
                continue
            limit = order.limit_price
            if order.side == "buy":
                if low > limit * (1.0 - buffer):
                    continue
                price = min(open_, limit)
                maker = open_ >= limit
                fee_rate = self.config.maker_fee if maker else self.config.taker_fee
                max_qty = available_cash / (price * (1.0 + fee_rate))
                qty = min(order.qty, max_qty)
            else:
                if high < limit * (1.0 + buffer):
                    continue
                price = max(open_, limit)
                maker = open_ <= limit
                fee_rate = self.config.maker_fee if maker else self.config.taker_fee
                qty = min(order.qty, available_qty)
            if qty <= EPS:
                continue
            fee = qty * price * fee_rate
            fills.append(Fill(order.side, price, qty, fee, maker, order.tag))
            self.orders.remove(order)
            if order.side == "buy":
                available_cash -= qty * price + fee
            else:
                available_qty -= qty
                available_cash += qty * price - fee

        # 4) Age and expire unfilled entry orders.
        for order in list(self.orders):
            if order.kind != "limit":
                continue
            order.age += 1
            if order.ttl and order.age >= order.ttl:
                self.orders.remove(order)
        return fills

    # -------------------------------------------------------------- helpers
    @property
    def pending(self) -> list[Order]:
        return list(self.orders)

    def _place(self, order: Order) -> None:
        self.orders.append(order)

    def _cancel(self, tag: str) -> None:
        self.orders = [order for order in self.orders if order.tag != tag]

    def _entry_order(self) -> Order | None:
        return next((order for order in self.orders if order.tag == "entry"), None)

    def _stop_order(self) -> Order | None:
        return next((order for order in self.orders if order.tag == "stop"), None)
