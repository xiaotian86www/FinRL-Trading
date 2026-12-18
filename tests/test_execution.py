"""Tests for Phase-1 order execution and the orders-mode environment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import BTCPositionEnv, build_features  # noqa: E402
from execution import ExecutionConfig, Order, OrderEngine  # noqa: E402


def test_execution_config_rejects_bad_values():
    with pytest.raises(ValueError):
        ExecutionConfig(entry_order_type="stop")
    with pytest.raises(ValueError):
        ExecutionConfig(exit_order_type="stop")
    with pytest.raises(ValueError):
        ExecutionConfig(stop_loss_pct=1.0)


def test_limit_order_requires_an_explicit_price():
    with pytest.raises(ValueError, match="limit_price"):
        Order(side="buy", kind="limit", qty=1.0, tag="entry")
    with pytest.raises(ValueError, match="limit_price"):
        Order(side="sell", kind="limit", qty=1.0, limit_price=0.0, tag="exit")
    with pytest.raises(ValueError, match="limit_price"):
        Order(side="buy", kind="market", qty=1.0, limit_price=100.0, tag="entry")


def test_order_tag_is_required_and_non_empty():
    with pytest.raises(TypeError):
        Order(side="buy", kind="market", qty=1.0)
    with pytest.raises(ValueError, match="tag"):
        Order(side="buy", kind="market", qty=1.0, tag="")


def test_unfilled_buy_limit_is_cancelled_after_next_bar():
    engine = OrderEngine(ExecutionConfig(maker_fee=0.0005, taker_fee=0.001))
    engine.submit(Order(side="buy", kind="limit", qty=1.0, limit_price=99.0, tag="entry"))

    assert engine.on_bar(101.0, 102.0, 100.0, 101.0, 1.0, btc_qty=0.0, cash=1_000.0) == []
    assert engine.pending == []
    # The order is gone, so a later bar trading through 99 cannot fill it.
    assert engine.on_bar(98.0, 99.0, 97.0, 98.0, 1.0, btc_qty=0.0, cash=1_000.0) == []


def test_unfilled_sell_limit_rests_and_can_fill_on_a_later_bar():
    engine = OrderEngine(ExecutionConfig(maker_fee=0.0005, taker_fee=0.001))
    engine.submit(Order(side="sell", kind="limit", qty=1.0, limit_price=101.0, tag="exit"))

    assert engine.on_bar(99.0, 100.0, 98.0, 99.5, 1.0, btc_qty=1.0, cash=0.0) == []
    assert len(engine.pending) == 1
    assert engine.pending[0].side == "sell"
    fills = engine.on_bar(100.0, 102.0, 99.0, 101.0, 1.0, btc_qty=1.0, cash=0.0)
    assert len(fills) == 1
    assert fills[0].price == pytest.approx(101.0)
    assert fills[0].maker is True
    assert engine.pending == []


def test_order_book_keeps_one_ordinary_and_one_stop_order():
    engine = OrderEngine(ExecutionConfig())
    engine.submit(Order(side="buy", kind="limit", qty=1.0, limit_price=99.0, tag="entry"))
    engine.submit(Order(side="sell", kind="limit", qty=1.0, limit_price=101.0, tag="exit"))
    assert len(engine.pending) == 1
    assert engine.pending[0].side == "sell"

    engine.submit(Order(side="sell", kind="stop", qty=1.0, stop_price=95.0, tag="stop"))
    engine.submit(Order(side="sell", kind="stop", qty=1.0, stop_price=94.0, tag="stop"))
    assert len(engine.pending) == 2
    stops = [order for order in engine.pending if order.kind == "stop"]
    assert [order.stop_price for order in stops] == [94.0]

    # A closing market order overwrites the ordinary slot but keeps the stop.
    # The stop is checked first, exits the position, and cancels the market
    # order before it can execute on the same bar.
    engine.submit(Order(side="sell", kind="market", qty=1.0, tag="exit"))
    assert len(engine.pending) == 2
    assert sorted(order.kind for order in engine.pending) == ["market", "stop"]
    fills = engine.on_bar(96.0, 97.0, 93.0, 95.0, 1.0, btc_qty=1.0, cash=0.0)
    assert len(fills) == 1
    assert fills[0].price == pytest.approx(94.0)
    assert fills[0].tag == "stop"
    assert fills[0].maker is False
    assert engine.pending == []


def test_cancel_exit_removes_the_close_order_but_keeps_stop_and_entry():
    engine = OrderEngine(ExecutionConfig())
    engine.submit(Order(side="buy", kind="limit", qty=1.0, limit_price=99.0, tag="entry"))
    assert engine.cancel_exit() == []
    assert len(engine.pending) == 1

    engine.submit(Order(side="sell", kind="limit", qty=1.0, limit_price=101.0, tag="exit"))
    engine.submit(Order(side="sell", kind="stop", qty=1.0, stop_price=90.0, tag="stop"))
    cancelled = engine.cancel_exit()
    assert [order.kind for order in cancelled] == ["limit"]
    assert len(engine.pending) == 1
    assert engine.pending[0].kind == "stop"

    engine.submit(Order(side="sell", kind="market", qty=1.0, tag="exit"))
    cancelled = engine.cancel_exit()
    assert [order.kind for order in cancelled] == ["market"]
    assert len(engine.pending) == 1
    assert engine.pending[0].kind == "stop"


def test_custom_tags_do_not_change_routing_or_cancellation():
    engine = OrderEngine(ExecutionConfig(entry_order_type="limit", stop_loss_pct=0.1))
    engine.submit(Order(side="buy", kind="limit", qty=1.0, limit_price=99.0, tag="manual_entry"))
    # Target 0 cancels the ordinary buy slot regardless of its audit label.
    engine.on_decision(0.0, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    assert engine.pending == []

    # An explicit stop with a custom tag is still the stop slot: sync_stop
    # keeps it when unchanged, overwrites it when resized, and removes it
    # when stop_loss_pct is disabled.
    engine.submit(Order(side="sell", kind="stop", qty=1.0, stop_price=90.0, tag="protection"))
    engine.sync_stop(1.0, 100.0)
    assert [(order.kind, order.tag) for order in engine.pending] == [("stop", "protection")]
    engine.sync_stop(2.0, 100.0)
    assert [(order.kind, order.qty, order.tag) for order in engine.pending] == [
        ("stop", 2.0, "stop")
    ]
    disabled = OrderEngine(ExecutionConfig(stop_loss_pct=0.0))
    disabled.submit(Order(side="sell", kind="stop", qty=1.0, stop_price=90.0, tag="protection"))
    disabled.sync_stop(1.0, 100.0)
    assert disabled.pending == []

    # A buy with a custom tag is still the entry slot and is still refreshed.
    entry = OrderEngine(ExecutionConfig(entry_order_type="limit", limit_offset_bps=10.0))
    entry.submit(Order(side="buy", kind="limit", qty=1.0, limit_price=90.0, tag="dip"))
    entry.on_decision(0.5, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    buys = [order for order in entry.pending if order.side == "buy"]
    assert len(buys) == 1
    assert buys[0].limit_price == pytest.approx(99.9)
    assert buys[0].tag == "entry"

    # The audit label is copied to fills unchanged.
    exit_engine = OrderEngine(ExecutionConfig(maker_fee=0.0, taker_fee=0.0))
    exit_engine.submit(Order(side="sell", kind="market", qty=1.0, tag="take_profit"))
    fills = exit_engine.on_bar(100.0, 101.0, 99.0, 100.0, 1.0, btc_qty=1.0, cash=0.0)
    assert [fill.tag for fill in fills] == ["take_profit"]


def test_sell_limit_fills_as_maker_at_its_price():
    engine = OrderEngine(ExecutionConfig(maker_fee=0.0005, taker_fee=0.001))
    engine.submit(Order(side="sell", kind="limit", qty=2.0, limit_price=101.0, tag="exit"))
    fills = engine.on_bar(99.0, 102.0, 98.0, 101.5, 1.0, btc_qty=2.0, cash=0.0)

    assert len(fills) == 1
    assert fills[0].side == "sell"
    assert fills[0].price == pytest.approx(101.0)
    assert fills[0].qty == pytest.approx(2.0)
    assert fills[0].maker is True
    assert fills[0].fee == pytest.approx(2.0 * 101.0 * 0.0005)


def test_buy_and_sell_market_orders_both_fill():
    engine = OrderEngine(ExecutionConfig(taker_fee=0.001))
    engine.submit(Order(side="buy", kind="market", qty=1.0, tag="entry"))
    buy = engine.on_bar(100.0, 101.0, 99.0, 100.5, 1.0, btc_qty=0.0, cash=1_000.0)
    assert [(fill.side, fill.price) for fill in buy] == [("buy", pytest.approx(100.0))]

    engine.submit(Order(side="sell", kind="market", qty=1.0, tag="exit"))
    sell = engine.on_bar(101.0, 102.0, 100.0, 101.5, 1.0, btc_qty=1.0, cash=0.0)
    assert [(fill.side, fill.price) for fill in sell] == [("sell", pytest.approx(101.0))]


def test_target_weight_exit_limit_rests_until_filled():
    engine = OrderEngine(
        ExecutionConfig(
            maker_fee=0.0005,
            taker_fee=0.001,
            entry_order_type="market",
            exit_order_type="limit",
            limit_offset_bps=10.0,
        )
    )
    engine.on_decision(1.0, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    buy = engine.on_bar(100.0, 101.0, 99.5, 100.0, 1.0, btc_qty=0.0, cash=10_000.0)
    qty = buy[0].qty
    cash = 10_000.0 - qty * buy[0].price - buy[0].fee
    engine.sync_stop(qty, buy[0].price)

    engine.on_decision(0.0, 100.0, cash + qty * 100.0, qty, buy[0].price, cash)
    pending = engine.pending
    assert len(pending) == 1
    assert pending[0].side == "sell"
    assert pending[0].kind == "limit"
    assert pending[0].limit_price == pytest.approx(100.1)
    fills = engine.on_bar(100.0, 100.05, 99.5, 100.0, 1.0, btc_qty=qty, cash=cash)
    assert fills == []
    assert len(engine.pending) == 1
    fills = engine.on_bar(100.0, 101.0, 99.5, 100.8, 1.0, btc_qty=qty, cash=cash)
    assert len(fills) == 1
    assert fills[0].price == pytest.approx(100.1)
    assert engine.pending == []


def test_market_entry_fills_at_next_open_with_taker_fee():
    engine = OrderEngine(ExecutionConfig(taker_fee=0.001, entry_order_type="market"))
    engine.on_decision(0.5, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    fills = engine.on_bar(101.0, 102.0, 100.5, 101.5, 1.0, btc_qty=0.0, cash=10_000.0)

    assert len(fills) == 1
    fill = fills[0]
    assert fill.side == "buy"
    assert fill.price == pytest.approx(101.0)
    assert fill.maker is False
    assert fill.qty == pytest.approx(5_000.0 / (100.0 * 1.001))
    assert fill.fee == pytest.approx(fill.qty * 101.0 * 0.001)


def test_limit_entry_is_maker_when_price_trades_through():
    config = ExecutionConfig(maker_fee=0.0005, taker_fee=0.001, limit_offset_bps=10.0)
    engine = OrderEngine(config)
    engine.on_decision(1.0, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    fills = engine.on_bar(101.0, 102.0, 99.5, 101.0, 1.0, btc_qty=0.0, cash=10_000.0)

    assert len(fills) == 1
    assert fills[0].price == pytest.approx(99.9)
    assert fills[0].maker is True
    assert fills[0].fee == pytest.approx(fills[0].qty * 99.9 * 0.0005)


def test_limit_entry_gap_through_pays_taker():
    config = ExecutionConfig(maker_fee=0.0005, taker_fee=0.001, limit_offset_bps=10.0)
    engine = OrderEngine(config)
    engine.on_decision(1.0, 100.0, 10_000.0, 0.0, 0.0, 10_000.0)
    fills = engine.on_bar(99.0, 99.5, 98.0, 99.2, 1.0, btc_qty=0.0, cash=10_000.0)

    assert len(fills) == 1
    assert fills[0].price == pytest.approx(99.0)
    assert fills[0].maker is False


def test_stop_gap_fills_at_open_and_clears_orders():
    engine = OrderEngine(ExecutionConfig(stop_loss_pct=0.1, taker_fee=0.001))
    engine.sync_stop(1.0, 100.0)
    fills = engine.on_bar(80.0, 85.0, 79.0, 81.0, 1.0, btc_qty=1.0, cash=0.0)

    assert len(fills) == 1
    assert fills[0].side == "sell"
    assert fills[0].price == pytest.approx(80.0)
    assert fills[0].maker is False
    assert engine.pending == []


def test_stop_is_checked_before_market_buy():
    engine = OrderEngine(
        ExecutionConfig(
            entry_order_type="market",
            stop_loss_pct=0.1,
            taker_fee=0.001,
        )
    )
    engine.sync_stop(1.0, 100.0)
    engine.on_decision(0.5, 100.0, 10_000.0, 1.0, 100.0, 10_000.0)
    assert sorted(order.kind for order in engine.pending) == ["market", "stop"]

    fills = engine.on_bar(100.0, 101.0, 85.0, 90.0, 1.0, btc_qty=1.0, cash=10_000.0)

    assert len(fills) == 1
    assert fills[0].side == "sell"
    assert fills[0].price == pytest.approx(90.0)
    assert fills[0].qty == pytest.approx(1.0)
    assert engine.pending == []


def _execution_frame(n: int = 1000, seed: int = 11) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "close": 30_000.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0005, 0.02, n))),
        }
    )
    frame["open"] = frame["close"].shift(1).fillna(frame["close"].iloc[0])
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.002
    frame["low"] = frame[["open", "close"]].min(axis=1) * 0.998
    frame["volume"] = np.random.default_rng(seed + 1).lognormal(10.0, 0.5, n)
    return build_features(frame)


def test_orders_env_pure_market_accounts_for_next_open():
    frame = _execution_frame()
    fee = 0.001
    env = BTCPositionEnv(
        frame,
        window=5,
        fee=fee,
        initial_cash=10_000.0,
        action_smoothing=1.0,
        rebalance_threshold=0.0,
        decision_interval=1,
        execution_config=ExecutionConfig(
            maker_fee=fee,
            taker_fee=fee,
            entry_order_type="market",
            slippage_bps=0.0,
            stop_loss_pct=0.0,
        ),
    )
    env.reset()
    start_equity = env.equity
    decision_price = env.close[env.t]
    fill_price = env.open[env.t + 1]
    close_price = env.close[env.t + 1]

    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))

    qty = start_equity / decision_price / (1.0 + fee)
    fill_fee = qty * fill_price * fee
    expected_equity = start_equity - qty * fill_price - fill_fee + qty * close_price
    assert info["fill_count"] == 1
    assert info["taker_fee_paid"] == pytest.approx(fill_fee)
    assert info["maker_fee_paid"] == 0.0
    assert info["equity"] == pytest.approx(expected_equity)
    assert info["turnover"] == pytest.approx(qty * fill_price / start_equity)
    assert info["cost"] == pytest.approx(fill_fee / start_equity)
    assert info["weight"] == pytest.approx(qty * close_price / expected_equity)


def test_orders_history_exposes_execution_columns():
    frame = _execution_frame()
    env = BTCPositionEnv(
        frame,
        window=5,
        execution_config=ExecutionConfig(entry_order_type="market"),
    )
    env.reset()
    env.step(np.array([0.5], dtype=np.float32))
    history = env.history()

    for column in (
        "cash",
        "btc_qty",
        "avg_entry",
        "realized_pnl",
        "unrealized_pnl",
        "fill_count",
        "maker_fee_paid",
        "taker_fee_paid",
    ):
        assert column in history.columns
    assert history["fill_count"].iloc[0] == 1


def test_env_step_orders_honours_explicit_price_and_cancels_unfilled_limit():
    frame = _execution_frame()
    env = BTCPositionEnv(
        frame,
        window=5,
        fee=0.0,
        execution_config=ExecutionConfig(
            maker_fee=0.0,
            taker_fee=0.0,
            stop_loss_pct=0.0,
        ),
    )
    env.reset()
    too_low = env.low[env.t + 1] * 0.5
    _, _, _, _, info = env.step_orders(
        [Order(side="buy", kind="limit", qty=0.01, limit_price=too_low, tag="entry")]
    )
    assert info["fill_count"] == 0
    assert info["pending_orders"] == 0
    assert env.engine.pending == []

    _, _, _, _, info = env.step_orders(
        [Order(side="buy", kind="market", qty=0.01, tag="entry")]
    )
    assert info["fill_count"] == 1
    assert info["btc_qty"] == pytest.approx(0.01)

    # A sell limit is a closing order: it is not auto-cancelled after an
    # unfilled bar and survives an empty step until manually cancelled.
    _, _, _, _, info = env.step_orders(
        [Order(side="sell", kind="limit", qty=0.01, limit_price=1e12, tag="exit")]
    )
    assert info["fill_count"] == 0
    assert info["pending_orders"] == 1
    _, _, _, _, info = env.step_orders([])
    assert info["fill_count"] == 0
    assert info["pending_orders"] == 1
    assert env.engine.pending[0].side == "sell"

    cancelled = env.engine.cancel_exit()
    assert [order.kind for order in cancelled] == ["limit"]
    assert env.engine.pending == []
    _, _, _, _, info = env.step_orders([])
    assert info["pending_orders"] == 0


def test_orders_env_zero_fee_market_fills_at_open():
    frame = _execution_frame()
    env = BTCPositionEnv(
        frame,
        window=5,
        fee=0.0,
        initial_cash=10_000.0,
        action_smoothing=1.0,
        rebalance_threshold=0.0,
        decision_interval=1,
        execution_config=ExecutionConfig(
            maker_fee=0.0,
            taker_fee=0.0,
            entry_order_type="market",
            slippage_bps=0.0,
        ),
    )
    env.reset()
    start_equity = env.equity
    qty = start_equity / env.close[env.t]
    expected = start_equity - qty * env.open[env.t + 1] + qty * env.close[env.t + 1]

    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))

    assert info["fill_count"] == 1
    assert info["taker_fee_paid"] == 0.0
    assert info["equity"] == pytest.approx(expected)
    assert info["weight"] == pytest.approx(qty * env.close[env.t] / expected)


def test_orders_realized_and_unrealized_pnl_reconcile_to_equity():
    frame = _execution_frame()
    env = BTCPositionEnv(
        frame,
        window=5,
        fee=0.001,
        execution_config=ExecutionConfig(
            maker_fee=0.0005,
            taker_fee=0.001,
            entry_order_type="market",
            stop_loss_pct=0.05,
        ),
    )
    env.reset()
    for action in (1.0, 1.0, 0.0, 0.5, 0.0):
        _, _, terminated, truncated, _ = env.step(np.array([action], dtype=np.float32))
        if terminated or truncated:
            break

    history = env.history()
    np.testing.assert_allclose(
        history["realized_pnl"] + history["unrealized_pnl"],
        history["equity"] - env.initial_cash,
        rtol=1e-9,
        atol=1e-6,
    )
