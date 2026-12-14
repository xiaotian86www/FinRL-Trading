"""Tests for the intraday (15-minute) feature builder and annualisation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import (  # noqa: E402
    DAILY_FEATURE_COLUMNS,
    INTRADAY_FEATURE_COLUMNS,
    BTCPositionEnv,
    FeatureScaler,
    build_features,
    feature_columns,
    periods_per_year,
)
from execution import ExecutionConfig  # noqa: E402
from scripts.rl_btc_backtest import (  # noqa: E402
    COMPACT_DAILY_FEATURES,
    COMPACT_INTRADAY_FEATURES,
    metrics_from_returns,
    resolve_timeframe,
    select_window,
    validate_windows,
)


def make_15m_frame(n: int = 4000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n, freq="15min")
    returns = rng.normal(0.0, 0.002, n)
    close = 40_000 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.0002, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.001, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.001, n))),
            "close": close,
            "volume": rng.lognormal(8, 0.5, n),
        }
    )


def test_periods_per_year_and_feature_sets():
    assert periods_per_year(1440) == 365
    assert periods_per_year(60) == 8760
    assert periods_per_year(15) == 35040
    assert feature_columns(1440) != feature_columns(15)
    assert feature_columns(15) == INTRADAY_FEATURE_COLUMNS
    for bad in (7, 0, -15):
        try:
            periods_per_year(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for bar_minutes={bad}")


def test_default_feature_selection_is_a_compact_subset():
    intraday = COMPACT_INTRADAY_FEATURES
    assert len(intraday) == 11
    # A subset of the full set, in the same order.
    assert intraday == [name for name in INTRADAY_FEATURE_COLUMNS if name in set(intraday)]
    assert not {"tod_sin", "tod_cos", "dow_sin", "dow_cos", "vol_z"} & set(intraday)
    assert {"rsi14", "dd1d", "vol1d"} <= set(intraday)

    daily = COMPACT_DAILY_FEATURES
    assert len(daily) == 10
    assert daily == [name for name in DAILY_FEATURE_COLUMNS if name in set(daily)]
    assert "dow_sin" not in daily and "dow_cos" not in daily and "vol_z" not in daily


def test_intraday_features_are_causal():
    frame = make_15m_frame()
    base = build_features(frame, bar_minutes=15)

    shocked = frame.copy()
    shocked.loc[shocked.index[-1], ["close", "high", "low"]] *= 1.05
    after = build_features(shocked, bar_minutes=15)

    cutoff = base["date"].iloc[-2]
    left = base[base["date"] <= cutoff][INTRADAY_FEATURE_COLUMNS].to_numpy()
    right = after[after["date"] <= cutoff][INTRADAY_FEATURE_COLUMNS].to_numpy()
    assert np.allclose(left, right), "future bars leaked into past intraday features"


def test_intraday_features_are_finite_and_time_aware():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    assert not featured[INTRADAY_FEATURE_COLUMNS].isna().any().any()
    assert len(featured) > 3000
    # Time-of-day features must actually vary within a full 96-bar day.
    counts = featured.groupby(featured["date"].dt.date).size()
    full_day = counts[counts == 96].index[0]
    day = featured[featured["date"].dt.date == full_day]
    assert day["tod_sin"].nunique() > 10


def test_intraday_env_accepts_intraday_features():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    scaled = scaler.transform(featured)
    env = BTCPositionEnv(scaled, window=32, fee=0.001, feature_cols=cols)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (32 * len(cols) + 1,)
    assert env.observation_space.contains(obs)


def test_no_trade_band_suppresses_small_rebalances():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    scaled = scaler.transform(featured)
    env = BTCPositionEnv(
        scaled,
        window=32,
        fee=0.0,
        feature_cols=cols,
        action_smoothing=0.1,
        rebalance_threshold=0.05,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
    )
    env.reset(seed=0)
    info = None
    for _ in range(35):
        _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    held_weight = info["weight"]
    assert held_weight > 0.9

    # a 3% weight request is inside the 5% band -> no trade
    _, _, _, _, info = env.step(np.array([min(held_weight + 0.03, 1.0)], dtype=np.float32))
    assert info["turnover"] == 0.0
    assert abs(info["weight"] - held_weight) < 0.01

    # a full exit is far outside the band and must trade (one smoothing step)
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    assert 0.04 < info["turnover"] < 0.12


def test_no_trade_band_rejects_invalid_values():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    scaled = scaler.transform(featured)
    try:
        BTCPositionEnv(scaled, window=32, feature_cols=cols, rebalance_threshold=-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a negative rebalance_threshold")


def test_decision_interval_limits_rebalances():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    scaled = scaler.transform(featured)
    env = BTCPositionEnv(
        scaled,
        window=32,
        fee=0.0,
        feature_cols=cols,
        action_smoothing=1.0,
        decision_interval=4,
        execution_config=ExecutionConfig(entry_order_type="market"),
    )
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["weight"] > 0.99  # first bar is a decision bar
    held = []
    for _ in range(3):
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        held.append(info["turnover"])
    assert max(held) == 0.0  # between decisions the book only drifts
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    assert info["weight"] < 0.01  # fourth bar is the next decision


def test_intraday_metrics_annualise_on_bar_count():
    per_bar = 0.0001
    returns = pd.Series([per_bar] * periods_per_year(15))
    metrics = metrics_from_returns(returns, periods_per_year=periods_per_year(15))
    assert abs(metrics["cagr"] - metrics["total_return"]) < 1e-12
    assert abs(metrics["cagr"] - ((1.0 + per_bar) ** periods_per_year(15) - 1.0)) < 1e-9


def test_select_window_is_half_open():
    frame = make_15m_frame(n=4 * 96)
    frame["date"] = pd.date_range("2023-12-30", periods=len(frame), freq="15min")
    train = select_window(frame, "2023-12-31", "2024-01-01")
    test = select_window(frame, "2024-01-01")
    assert len(train) == 96
    assert len(test) == 2 * 96
    assert train["date"].iloc[0] == pd.Timestamp("2023-12-31 00:00")
    assert train["date"].iloc[-1] == pd.Timestamp("2023-12-31 23:45")
    assert test["date"].iloc[0] == pd.Timestamp("2024-01-01 00:00")
    assert train["date"].iloc[-1] + pd.Timedelta(minutes=15) == test["date"].iloc[0]
    assert len(select_window(frame, "2024-01-01", "2024-01-02")) == 96


def test_validate_windows_is_half_open():
    validate_windows("2019-01-01", "2024-01-01", "2024-01-01", None)
    validate_windows("2019-01-01", "2024-01-01", "2024-01-01", "2025-01-01")
    bad = [
        ("2019-01-01", "2024-01-01", "2023-12-31", "2025-01-01"),
        ("2019-01-01", "2024-01-01", "2023-12-30", None),
        ("2024-01-01", "2023-01-01", "2024-06-01", None),
        ("2019-01-01", "2024-01-01", "2025-01-01", "2025-01-01"),
    ]
    for case in bad:
        try:
            validate_windows(*case)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"expected SystemExit for {case}")


def _timeframe_args(**overrides):
    import argparse

    base = dict(
        bar_minutes=15,
        data=None,
        window=10,
        episode_length=365,
        decision_interval=1,
        action_smoothing=1.0,
        rebalance_threshold=0.0,
        ma_lookback=200,
        gamma=0.99,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_resolve_timeframe_keeps_caller_values():
    args = _timeframe_args()
    path, ppy, bars_per_day = resolve_timeframe(args)
    assert (ppy, bars_per_day) == (periods_per_year(15), 96)
    assert path.name == "BTCUSDT_15m.csv"
    # Intraday runs get the plain literals (deliberately not the CLI defaults);
    # scaling them is the caller's job.
    assert (args.window, args.episode_length, args.ma_lookback) == (10, 365, 200)
    assert (args.decision_interval, args.action_smoothing, args.rebalance_threshold) == (
        1,
        1.0,
        0.0,
    )
    assert args.gamma == 0.99

    daily = _timeframe_args(bar_minutes=1440)
    path, ppy, bars_per_day = resolve_timeframe(daily)
    assert (ppy, bars_per_day) == (365, 1)
    assert path.name == "BTCUSDT_1d.csv"


def test_resolve_timeframe_rejects_invalid_values():
    for overrides in (
        {"window": 0},
        {"episode_length": 0},
        {"decision_interval": 0},
        {"ma_lookback": 0},
        {"action_smoothing": 0.0},
        {"rebalance_threshold": 1.0},
        {"gamma": 1.0},
    ):
        try:
            resolve_timeframe(_timeframe_args(**overrides))
        except SystemExit:
            pass
        else:
            raise AssertionError(f"expected SystemExit for {overrides}")


def test_resolve_timeframe_rejects_bad_bar_minutes():
    for bad in (7, 0, -15):
        try:
            resolve_timeframe(_timeframe_args(bar_minutes=bad))
        except SystemExit as exc:
            assert "divisor" in str(exc)
        else:
            raise AssertionError(f"expected SystemExit for --bar-minutes {bad}")
    # A valid divisor without a named CSV must ask for --data, not crash.
    try:
        resolve_timeframe(_timeframe_args(bar_minutes=720))
    except SystemExit as exc:
        assert "--data" in str(exc)
    else:
        raise AssertionError("expected SystemExit for an unnamed interval")


def test_resolve_timeframe_keeps_explicit_values():
    args = _timeframe_args(window=64, gamma=0.9, rebalance_threshold=0.0, decision_interval=1)
    resolve_timeframe(args)
    assert (args.window, args.gamma, args.rebalance_threshold, args.decision_interval) == (
        64,
        0.9,
        0.0,
        1,
    )


def test_reset_restarts_the_decision_phase():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    env = BTCPositionEnv(
        scaler.transform(featured),
        window=32,
        fee=0.0,
        feature_cols=cols,
        action_smoothing=1.0,
        decision_interval=4,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
    )
    env.reset(seed=0)
    env.step(np.array([1.0], dtype=np.float32))  # decision bar
    for _ in range(3):  # drift bars until the next decision
        env.step(np.array([0.0], dtype=np.float32))
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["weight"] > 0.99
    assert info["turnover"] > 0.99


def test_info_date_and_history_keep_the_bar_timestamp():
    featured = build_features(make_15m_frame(), bar_minutes=15)
    cols = feature_columns(15)
    scaler = FeatureScaler.fit(featured.iloc[:2000], columns=cols)
    env = BTCPositionEnv(scaler.transform(featured), window=32, feature_cols=cols)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    stamp = pd.Timestamp(env.dates[env.t])
    assert info["date"] == stamp.strftime("%Y-%m-%d %H:%M:%S")
    history = env.history()
    assert "bar_return" in history.columns
    assert "daily_return" not in history.columns


def test_build_features_accepts_a_column_subset():
    frame = make_15m_frame()
    full = build_features(frame, bar_minutes=15)
    subset = ["ret1", "vol_z", "tod_cos"]
    part = build_features(frame, bar_minutes=15, columns=subset)

    # Requested order is preserved, unselected features are gone, raw columns stay.
    assert list(part.columns[-len(subset) :]) == subset
    assert "trend5d" not in part.columns
    assert "close" in part.columns and "date" in part.columns
    assert not part[subset].isna().any().any()
    # A shorter warm-up means the subset can start earlier than the full build.
    assert len(part) > len(full)
    overlap = part[part["date"] >= full["date"].iloc[0]]
    assert np.allclose(overlap[subset].to_numpy(), full[subset].to_numpy())
    # Calendar-only columns need no warm-up at all.
    cal = build_features(
        frame, bar_minutes=15, columns=["tod_sin", "tod_cos", "dow_sin", "dow_cos"]
    )
    assert len(cal) == len(frame)

    # A comma separated string is accepted for CLI-style callers.
    also = build_features(frame, bar_minutes=15, columns="ret1, rsi14")
    assert list(also.columns[-2:]) == ["ret1", "rsi14"]

    # The env is happy with the reduced frame, no other change needed.
    scaler = FeatureScaler.fit(part.iloc[:2000], columns=subset)
    env = BTCPositionEnv(scaler.transform(part), window=32, fee=0.001, feature_cols=subset)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (32 * len(subset) + 1,)

    for bad in ("", "ret1,nope", ["ret1", "ret1"]):
        try:
            build_features(frame, bar_minutes=15, columns=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for columns={bad!r}")


def test_build_features_window_consumes_the_warmup_internally():
    frame = make_15m_frame()
    full = build_features(frame, bar_minutes=15)
    start = full["date"].iloc[200]
    end = full["date"].iloc[400]
    part = build_features(frame, bar_minutes=15, start=start, end=end)

    assert part["date"].iloc[0] == start
    assert part["date"].iloc[-1] == full["date"].iloc[399]
    assert len(part) == 200
    assert (part["date"] < end).all()
    assert np.allclose(
        part[INTRADAY_FEATURE_COLUMNS].to_numpy(),
        full[INTRADAY_FEATURE_COLUMNS].to_numpy()[200:400],
    )

    # Too little history before start is an error, not a silently shorter window.
    late = frame.loc[frame["date"] >= start]
    try:
        build_features(late, bar_minutes=15, start=start)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when the frame cannot warm up")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
