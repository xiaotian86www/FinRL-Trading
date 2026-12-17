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
from execution import ExecutionConfig, OrderEngine  # noqa: E402


def test_execution_config_rejects_bad_values():
    with pytest.raises(ValueError):
        ExecutionConfig(entry_order_type="stop")
    with pytest.raises(ValueError):
        ExecutionConfig(stop_loss_pct=1.0)
    with pytest.raises(ValueError):
        ExecutionConfig(order_ttl=0)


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
