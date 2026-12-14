"""Tests for the BTC-USDT position environment and backtest metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import FEATURE_COLUMNS, BTCPositionEnv, FeatureScaler, build_features  # noqa: E402
from execution import ExecutionConfig  # noqa: E402
from scripts.rl_btc_backtest import metrics_from_returns, simulate_target_weights  # noqa: E402


def make_frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    returns = rng.normal(0.0005, 0.03, n)
    close = 30_000 * np.exp(np.cumsum(returns))
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.01, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
            "close": close,
            "volume": rng.lognormal(10, 0.5, n),
        }
    )
    return frame


def test_features_are_causal():
    frame = make_frame()
    base = build_features(frame)

    shocked = frame.copy()
    shocked.loc[shocked.index[-1], ["close", "high", "low"]] *= 1.5
    after = build_features(shocked)

    # Everything up to the second-to-last row must be identical.
    cutoff = base["date"].iloc[-2]
    left = base[base["date"] <= cutoff][FEATURE_COLUMNS].to_numpy()
    right = after[after["date"] <= cutoff][FEATURE_COLUMNS].to_numpy()
    assert np.allclose(left, right), "future prices leaked into past features"


def test_features_have_no_nan_and_columns():
    featured = build_features(make_frame())
    assert not featured[FEATURE_COLUMNS].isna().any().any()
    assert not featured["date"].duplicated().any()
    assert featured["date"].is_monotonic_increasing


def test_scaler_uses_train_statistics():
    featured = build_features(make_frame())
    train, test = featured.iloc[:200], featured.iloc[200:]
    scaler = FeatureScaler.fit(train)
    scaled = scaler.transform(test)
    # The test split was not used to fit the mean, so its mean stays non-zero.
    assert abs(float(scaled["ret1"].mean())) > 1e-9
    assert np.isfinite(scaled[FEATURE_COLUMNS].to_numpy()).all()


def test_env_observation_shape_and_bounds():
    featured = build_features(make_frame())
    env = BTCPositionEnv(featured, window=10, fee=0.001)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (10 * len(FEATURE_COLUMNS) + 1,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_zero_weight_keeps_equity_flat():
    featured = build_features(make_frame())
    env = BTCPositionEnv(featured, window=10, fee=0.001, initial_cash=1000.0)
    env.reset(seed=0)
    equity = env.initial_cash
    for _ in range(20):
        _obs, _r, terminated, _tr, info = env.step([0.0])
        assert info["turnover"] == 0.0
        assert abs(info["equity"] - equity) < 1e-9
        equity = info["equity"]
        if terminated:
            break


def test_entry_fee_and_full_exposure_math():
    featured = build_features(make_frame())
    env = BTCPositionEnv(
        featured,
        window=10,
        fee=0.001,
        initial_cash=1000.0,
        execution_config=ExecutionConfig(entry_order_type="market"),
    )
    env.reset(seed=0)
    start_equity = env.equity
    decision_price = env.close[env.t]
    fill_price = env.open[env.t + 1]
    close_price = env.close[env.t + 1]
    qty = start_equity / decision_price / 1.001
    fill_fee = qty * fill_price * 0.001
    expected_equity = start_equity - qty * fill_price - fill_fee + qty * close_price

    _obs, _r, _term, _tr, info = env.step([1.0])
    assert info["fill_count"] == 1
    assert info["turnover"] == pytest.approx(qty * fill_price / start_equity)
    assert info["cost"] == pytest.approx(fill_fee / start_equity)
    assert info["taker_fee_paid"] == pytest.approx(fill_fee)
    assert info["equity"] == pytest.approx(expected_equity)
    assert info["weight"] == pytest.approx(qty * close_price / expected_equity)


def test_action_is_clipped_to_long_only():
    featured = build_features(make_frame())
    env = BTCPositionEnv(
        featured,
        window=10,
        fee=0.001,
        execution_config=ExecutionConfig(entry_order_type="market"),
    )
    env.reset(seed=0)
    _obs, _r, _term, _tr, info = env.step([3.0])
    assert info["fill_count"] == 1
    assert 0.9 < info["weight"] <= 1.0
    assert info["turnover"] <= 1.0
    env.reset(seed=0)
    _obs, _r, _term, _tr, info = env.step([-2.0])
    assert info["weight"] == 0.0
    assert info["turnover"] == 0.0


def test_history_length_and_equity_path():
    featured = build_features(make_frame())
    env = BTCPositionEnv(
        featured,
        window=10,
        fee=0.001,
        execution_config=ExecutionConfig(entry_order_type="market"),
    )
    env.reset(seed=0)
    done = False
    while not done:
        _obs, _r, terminated, truncated, _info = env.step([0.5])
        done = terminated or truncated
    history = env.history()
    assert len(history) == env.end_t - env.start_t
    manual = (1.0 + history["bar_return"]).cumprod() * env.initial_cash
    assert np.allclose(history["equity"].to_numpy(), manual.to_numpy())
    assert np.allclose(
        history["bar_return"],
        history["gross_return"] - history["transaction_cost"],
    )


def test_action_smoothing_limits_daily_move():
    frame = make_frame()
    # Fill at the prior close so the expected quantity is exact.
    frame["open"] = frame["close"].shift(1).fillna(frame["close"].iloc[0])
    featured = build_features(frame)
    env = BTCPositionEnv(
        featured,
        window=10,
        fee=0.0,
        action_smoothing=0.2,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
    )
    env.reset(seed=0)
    start_equity = env.equity
    decision_price = env.close[env.t]
    env.step([1.0])
    assert abs(env.btc_qty - 0.2 * start_equity / decision_price) < 1e-6
    assert env.turnovers[-1] <= 0.2 + 1e-9

    w_prev = env.weight
    equity_before = env.equity
    decision_price = env.close[env.t]
    expected_target = w_prev + 0.2 * (1.0 - w_prev)
    env.step([1.0])
    assert abs(env.btc_qty - expected_target * equity_before / decision_price) < 1e-6
    assert env.turnovers[-1] <= 0.2 + 1e-9


def test_time_limit_truncates_instead_of_terminating():
    featured = build_features(make_frame())
    env = BTCPositionEnv(featured, window=10, fee=0.001, episode_length=20)
    env.reset(seed=0)
    done = False
    steps = 0
    while not done:
        _obs, _r, terminated, truncated, _info = env.step([0.5])
        steps += 1
        done = terminated or truncated
    assert steps == 20
    assert truncated is True
    assert terminated is False


def test_metrics_and_weight_simulation():
    returns = pd.Series([0.01, -0.02, 0.03, 0.0])
    metrics = metrics_from_returns(returns)
    assert abs(metrics["total_return"] - ((1.01 * 0.98 * 1.03) - 1)) < 1e-12
    assert metrics["days"] == 4
    assert metrics["max_drawdown"] <= 0

    prices = np.array([100.0, 110.0, 99.0, 108.9])
    sim = simulate_target_weights(prices, np.array([1.0, 1.0, 1.0]), fee=0.0)
    expected = 110 / 100 * 99 / 110 * 108.9 / 99 - 1
    assert abs((sim["returns"] + 1).prod() - 1 - expected) < 1e-12


def test_build_features_accepts_a_column_subset():
    frame = make_frame()
    full = build_features(frame)
    subset = ["rsi14", "ret1", "dow_sin"]
    part = build_features(frame, columns=subset)

    assert list(part.columns[-len(subset) :]) == subset
    assert "macd_hist" not in part.columns and "trend50" not in part.columns
    assert "close" in part.columns and "date" in part.columns
    assert not part[subset].isna().any().any()
    # Calendar-only selections need no warm-up at all.
    cal = build_features(frame, columns=["dow_sin", "dow_cos"])
    assert len(cal) == len(frame)
    # Where the two builds overlap the values agree with the full build.
    overlap = part[part["date"] >= full["date"].iloc[0]]
    assert np.allclose(overlap[subset].to_numpy(), full[subset].to_numpy())

    also = build_features(frame, columns="ret1, rsi14")
    assert list(also.columns[-2:]) == ["ret1", "rsi14"]

    for bad in ("", "ret1,nope", ["ret1", "ret1"]):
        try:
            build_features(frame, columns=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for columns={bad!r}")


def test_build_features_window_consumes_the_warmup_internally():
    frame = make_frame()
    full = build_features(frame)
    start = full["date"].iloc[60]
    end = full["date"].iloc[200]
    part = build_features(frame, start=start, end=end)

    assert part["date"].iloc[0] == start
    assert part["date"].iloc[-1] == full["date"].iloc[199]
    assert len(part) == 140
    assert (part["date"] < end).all()
    assert np.allclose(part[FEATURE_COLUMNS].to_numpy(), full[FEATURE_COLUMNS].to_numpy()[60:200])

    # Too little history before start is an error, not a silently shorter window.
    late = frame.loc[frame["date"] >= start]
    try:
        build_features(late, start=start)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when the frame cannot warm up")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
