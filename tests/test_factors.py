"""Tests for the public causal factor benchmarks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from factors import FACTOR_NAMES, FACTOR_SPECS, factor_targets  # noqa: E402
from scripts.rl_btc_backtest import (  # noqa: E402
    _aggregate_factor_table,
    _factor_table,
    align_benchmark_targets,
)


def test_benchmark_targets_start_at_first_tradable_bar():
    signal = np.arange(10, dtype=float)
    aligned = align_benchmark_targets(signal, test_len=5, eval_start=2, n_eval=3)
    # Keep the full test tail (5..9), then skip the env warm-up (2 bars).
    np.testing.assert_array_equal(aligned, np.array([7.0, 8.0, 9.0]))
    with pytest.raises(ValueError):
        align_benchmark_targets(signal, test_len=0, eval_start=0, n_eval=0)
    with pytest.raises(ValueError):
        align_benchmark_targets(signal, test_len=20, eval_start=0, n_eval=0)


def make_frame(n: int = 500, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    close = 10_000 * np.exp(np.cumsum(rng.normal(0.0008, 0.035, n)))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.01, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
            "close": close,
            "volume": rng.lognormal(10, 0.5, n),
        }
    )


@pytest.mark.parametrize("name", FACTOR_NAMES)
def test_factor_targets_are_valid_weights(name):
    frame = make_frame()
    weights = factor_targets(name, frame)

    assert len(weights) == len(frame)
    assert weights.index.equals(frame.index)
    assert weights.name == name
    assert weights.notna().all()
    assert ((weights >= 0.0) & (weights <= 1.0)).all()


@pytest.mark.parametrize("name", FACTOR_NAMES)
def test_factor_targets_are_causal(name):
    frame = make_frame()
    base = factor_targets(name, frame)
    cutoff = frame.index[-10]
    shortened = factor_targets(name, frame.loc[:cutoff].copy())

    pd.testing.assert_series_equal(base.loc[:cutoff], shortened)


def test_ts_momentum_matches_definition_and_starts_in_cash():
    frame = make_frame(200, seed=3)
    close = frame["close"].to_numpy(dtype=float)
    weights = factor_targets("ts_momentum", frame).to_numpy()

    expected = np.zeros(len(frame), dtype=float)
    expected[31:] = (close[30:-1] / close[:-31] - 1.0 > 0.0).astype(float)
    assert np.allclose(weights, expected)
    assert (weights[:31] == 0.0).all()


def test_short_reversal_matches_definition():
    frame = make_frame(120, seed=4)
    close = frame["close"].to_numpy(dtype=float)
    weights = factor_targets("short_reversal", frame).to_numpy()

    expected = np.zeros(len(frame), dtype=float)
    expected[7:] = (close[7:] / close[:-7] - 1.0 < 0.0).astype(float)
    assert np.allclose(weights, expected)


def test_vol_managed_is_long_only_and_starts_in_cash():
    weights = factor_targets("vol_managed", make_frame(300))
    assert (weights.iloc[:20] == 0.0).all()
    assert (weights >= 0.0).all() and (weights <= 1.0).all()
    assert (weights.iloc[25:] > 0.0).any()


def test_intraday_momentum_uses_the_same_calendar_horizon():
    daily = make_frame(120, seed=5)
    blocks = []
    for row in daily.itertuples(index=False):
        dates = pd.date_range(row.date, periods=96, freq="15min")
        blocks.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "open": row.close,
                    "high": row.close,
                    "low": row.close,
                    "close": row.close,
                    "volume": row.volume,
                }
            )
        )
    intraday = pd.concat(blocks, ignore_index=True)

    daily_signal = factor_targets("ts_momentum", daily).to_numpy()
    intraday_signal = (
        factor_targets("ts_momentum", intraday, bar_minutes=15)
        .to_numpy()
        .reshape(len(daily), 96)
    )
    assert np.allclose(intraday_signal, daily_signal[:, None])


def test_factor_rejects_bad_inputs():
    frame = make_frame(60)
    with pytest.raises(ValueError):
        factor_targets("not_a_factor", frame)
    with pytest.raises(ValueError):
        factor_targets("ts_momentum", frame, bar_minutes=7)
    with pytest.raises(ValueError):
        factor_targets("ts_momentum", frame.drop(columns=["close"]))
    bad = frame.copy()
    bad.loc[0, "close"] = -1.0
    with pytest.raises(ValueError):
        factor_targets("ts_momentum", bad)


def test_factor_report_tables_always_render_definitions():
    description = FACTOR_SPECS["ts_momentum"]
    seed_row = {
        "total_return": 0.10,
        "sharpe": 0.50,
        "max_drawdown": -0.20,
        "turnover_per_year": 2.0,
        "annual_cost_drag": 0.01,
    }
    summary = {
        "config": {},
        "results": {"factor_ts_momentum": seed_row},
        "aggregate": {
            "results": {
                "factor_ts_momentum": {
                    "total_return": {"mean": 0.10, "std": 0.0},
                    "sharpe": {"mean": 0.50, "std": 0.0},
                    "max_drawdown": {"mean": -0.20, "std": 0.0},
                }
            }
        },
    }

    seed_lines = _factor_table(summary)
    aggregate_lines = _aggregate_factor_table(summary)
    assert any("factor_ts_momentum" in line and description in line for line in seed_lines)
    assert any("factor_ts_momentum" in line and description in line for line in aggregate_lines)
