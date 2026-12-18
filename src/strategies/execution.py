"""Deterministic, long-only order execution for :class:`BTCPositionEnv`.

The policy still emits a target BTC weight.  This module is the thin execution
layer between that weight and the accounting book:

    target weight -> entry limit / reduce market / protective stop -> fills

Phase 1 deliberately makes conservative, explicit assumptions:

* decisions at bar t are executed on bar t+1 only;
* buy and sell orders both support market and limit kinds; a limit order must
  carry an explicit positive ``limit_price``;
* opening (buy) limit orders are day orders for the next bar only: if they are
  not filled on that bar they are cancelled automatically;
* closing (sell) limit orders and protective stops persist across bars until
  filled or overwritten by a newer order;
* a market order executes at the next open and is not stored after that
  matching bar; unfilled market residuals are cancelled, and a stop triggered
  on the same bar clears all other orders before they can execute;
* the book holds at most one ordinary order (market or limit) and one stop;
  a newer ordinary order overwrites the old ordinary slot, and a newer stop
  overwrites the old stop slot; a pending closing-direction (sell) limit or
  market order can be cancelled with ``cancel_exit()``, while stops are not
  manually cancellable;
* routing and cancellation are structural (slot, side and kind); ``Order.tag``
  is a free-form, required audit label that is carried into every fill and
  becomes the trade's ``exit_reason`` when that fill closes the position;
* orders are never partially filled by the venue; cash and position are hard
  caps, so a gap can shrink the affordable quantity;
* OHLC bars cannot reveal the intrabar path, so stops are checked first, then
  market orders fill at the open, then limit orders; a gap through a trigger
  fills at the open;
* a resting limit order earns the maker fee, a market/stop order pays the taker
  fee, and a limit order that gaps through its price pays the taker fee.

No exchange connection, order book or latency model is implied.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EPS = 1e-12


@dataclass
class ExecutionConfig:
    """Fees and Phase-1 order rules (all prices are fractions, bps are bp)."""

    maker_fee: float = 0.001
    taker_fee: float = 0.001
    entry_order_type: str = "limit"  # "limit" (maker-first) or "market"
    exit_order_type: str = "market"  # "market" or resting "limit" above the close
    slippage_bps: float = 0.0
    limit_offset_bps: float = 10.0
    stop_loss_pct: float = 0.0
    fill_buffer_bps: float = 0.0
    order_refresh_threshold: float = 0.02

    def __post_init__(self) -> None:
        for name in ("maker_fee", "taker_fee"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 0.1:
                raise ValueError(f"{name} must be in [0, 0.1), got {value}")
        for name in ("entry_order_type", "exit_order_type"):
            if getattr(self, name) not in ("limit", "market"):
                raise ValueError(f"{name} must be 'limit' or 'market'")
        if self.slippage_bps < 0.0:
            raise ValueError("slippage_bps must be >= 0")
        if self.limit_offset_bps < 0.0:
            raise ValueError("limit_offset_bps must be >= 0")
        if not 0.0 <= self.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0, 1)")
        if self.fill_buffer_bps < 0.0:
            raise ValueError("fill_buffer_bps must be >= 0")
        if not 0.0 <= self.order_refresh_threshold < 1.0:
            raise ValueError("order_refresh_threshold must be in [0, 1)")


@dataclass
class Order:
    """A single order ticket; ``tag`` is a required free-form audit label."""

    side: str  # "buy" | "sell"
    kind: str  # "market" | "limit" | "stop"
    qty: float
    limit_price: float | None = None
    stop_price: float | None = None
    # Audit label only (e.g. "entry", "exit", "stop", or a caller's own label);
    # it is copied to Fill.tag and never used for routing or cancellation.
    tag: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if self.kind not in ("market", "limit", "stop"):
            raise ValueError("kind must be 'market', 'limit' or 'stop'")
        if not isinstance(self.tag, str) or not self.tag:
            raise ValueError("tag is required and must be a non-empty string")
        if not math.isfinite(self.qty) or self.qty <= 0.0:
            raise ValueError("qty must be finite and > 0")
        if self.kind == "limit":
            if (
                self.limit_price is None
                or not math.isfinite(self.limit_price)
                or self.limit_price <= 0.0
            ):
                raise ValueError("limit orders require a positive limit_price")
            if self.stop_price is not None:
                raise ValueError("limit orders must not set stop_price")
        else:
            if self.limit_price is not None:
                raise ValueError("only limit orders may set limit_price")
        if self.kind == "stop":
            if self.side != "sell":
                raise ValueError("stop orders are sell-only")
            if (
                self.stop_price is None
                or not math.isfinite(self.stop_price)
                or self.stop_price <= 0.0
            ):
                raise ValueError("stop orders require a positive stop_price")
        elif self.stop_price is not None:
            raise ValueError("only stop orders may set stop_price")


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

    def submit(self, order: Order) -> Order:
        """Queue an explicit order for the next matching bar.

        ``Order`` validates the ticket and the book enforces two slots: one
        ordinary order and one stop.  A buy limit is a day order; a sell limit
        and a sell stop rest across bars until filled or overwritten.  Market
        orders replace the ordinary slot and are queued for the next open.
        """
        self._place(order)
        return order

    def cancel_exit(self) -> list[Order]:
        """Cancel the pending closing-direction (sell) limit/market order.

        The ordinary slot can hold only one closing order, so no kind argument
        is needed.  Protective stops and buy orders are never removed here.
        """
        remaining: list[Order] = []
        cancelled: list[Order] = []
        for order in self.orders:
            if order.side == "sell" and order.kind in ("limit", "market"):
                cancelled.append(order)
            else:
                remaining.append(order)
        self.orders = remaining
        return cancelled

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

        Entry is a limit order below the decision close (or a market buy at the
        next open).  A reduction is a market sell, or a limit sell above the
        decision close when ``exit_order_type='limit'``.  The protective stop
        is maintained separately by ``sync_stop``.
        """
        if price <= 0.0 or equity <= 0.0:
            return
        target = min(max(float(target_weight), 0.0), 1.0)
        current = btc_qty * price / equity

        if target <= EPS:
            self._cancel_entry()
            self.cancel_exit()
            if btc_qty > EPS:
                self._place_exit(btc_qty, price)
            self._last_target = target
            return

        if target < current - EPS:
            self._cancel_entry()
            self.cancel_exit()
            qty = min(btc_qty, (current - target) * equity / price)
            if qty > EPS:
                self._place_exit(qty, price)
            self._last_target = target
            return

        # Increase (or hold) the position.  A target increase is filled with a
        # resting buy limit; an unchanged target keeps the existing order so it
        # is not cancelled and re-placed on every bar.
        self.cancel_exit()
        target_qty = target * equity / price
        delta_qty = target_qty - btc_qty
        if delta_qty > EPS:
            refresh = (
                self._last_target is None
                or abs(target - self._last_target) > self.config.order_refresh_threshold
            )
            if self.config.entry_order_type == "market":
                self._cancel_entry()
                fee_mult = 1.0 + self.config.taker_fee
                qty = delta_qty / fee_mult
                qty = min(qty, cash / (price * fee_mult))
                if qty > EPS:
                    self._place(Order("buy", "market", qty, tag="entry"))
            elif self._entry_order() is None or refresh:
                self._cancel_entry()
                limit_price = price * (1.0 - self.config.limit_offset_bps / 10_000.0)
                if limit_price > 0.0:
                    fee_mult = 1.0 + self.config.maker_fee
                    qty = delta_qty / fee_mult
                    qty = min(qty, cash / (limit_price * fee_mult))
                    if qty > EPS:
                        self._place(
                            Order(
                                side="buy",
                                kind="limit",
                                qty=qty,
                                limit_price=limit_price,
                                tag="entry",
                            )
                        )
        else:
            self._cancel_entry()
        self._last_target = target

    def sync_stop(self, btc_qty: float, avg_entry: float) -> None:
        """Keep exactly one protective stop for the current long position."""
        if self.config.stop_loss_pct <= 0.0 or btc_qty <= EPS or avg_entry <= 0.0:
            self._cancel_stop()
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
        self._cancel_stop()
        self._place(
            Order(side="sell", kind="stop", qty=btc_qty, stop_price=stop_price, tag="stop")
        )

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

        Stops are checked first (the conservative assumption when a bar can
        trigger both a stop and an entry), then market orders execute at the
        next open, then limit orders.
        A gap through any trigger executes at the open, which is the only price
        we can defend from OHLC data.
        """
        fills: list[Fill] = []
        available_qty = max(float(btc_qty), 0.0)
        available_cash = max(float(cash), 0.0)
        slip = self.config.slippage_bps / 10_000.0

        # 1) Protective stops.  They are conditional on the bar trading at or
        # below the stop; a stopped-out long is flat and cancels all other
        # orders for that position.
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

        # 2) Market orders (entries, risk reduction and exits) at the next open.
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

        # 4) Lifecycle after the matching bar: opening (buy) limits are day
        # orders, market residuals are one-shot, while closing (sell) limits
        # and stops rest until filled or overwritten.  A flat book cannot keep
        # a protective stop.
        if available_qty <= EPS:
            self.orders = [order for order in self.orders if order.kind != "stop"]
        self.orders = [
            order
            for order in self.orders
            if order.kind == "stop"
            or (order.kind == "limit" and order.side == "sell")
        ]
        return fills

    # -------------------------------------------------------------- helpers
    @property
    def pending(self) -> list[Order]:
        return list(self.orders)

    def _place(self, order: Order) -> None:
        """Place into one of two slots: ordinary (market/limit) or stop."""
        if order.kind == "stop":
            self.orders = [other for other in self.orders if other.kind != "stop"]
        else:
            self.orders = [other for other in self.orders if other.kind == "stop"]
        self.orders.append(order)

    def _place_exit(self, qty: float, decision_price: float) -> None:
        if self.config.exit_order_type == "market":
            self._place(Order(side="sell", kind="market", qty=qty, tag="exit"))
            return
        limit_price = decision_price * (1.0 + self.config.limit_offset_bps / 10_000.0)
        if limit_price <= 0.0:
            return
        self._place(
            Order(side="sell", kind="limit", qty=qty, limit_price=limit_price, tag="exit")
        )

    def _cancel_entry(self) -> None:
        """Remove the ordinary-slot buy order, keeping exits and stops."""
        self.orders = [
            order
            for order in self.orders
            if not (order.kind != "stop" and order.side == "buy")
        ]

    def _cancel_stop(self) -> None:
        self.orders = [order for order in self.orders if order.kind != "stop"]

    def _entry_order(self) -> Order | None:
        return next(
            (
                order
                for order in self.orders
                if order.kind != "stop" and order.side == "buy"
            ),
            None,
        )

    def _stop_order(self) -> Order | None:
        return next((order for order in self.orders if order.kind == "stop"), None)
