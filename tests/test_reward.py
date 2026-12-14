"""Tests for the reward config, trade-close terms and multi-seed helpers."""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import BTCPositionEnv, build_features  # noqa: E402
from execution import ExecutionConfig  # noqa: E402
from reward import RewardConfig  # noqa: E402
from scripts.rl_btc_backtest import (  # noqa: E402
    block_bootstrap,
    build_reward_config,
    evaluate_policy,
    parse_seeds,
    trade_metrics,
)


def make_frame(n: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    returns = rng.normal(0.0005, 0.02, n)
    close = 30_000 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.001, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.008, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.008, n))),
            "close": close,
            "volume": rng.lognormal(10, 0.5, n),
        }
    )


def make_env(**kwargs) -> BTCPositionEnv:
    frame = build_features(make_frame())
    return BTCPositionEnv(frame, window=10, **kwargs)


def test_reward_config_rejects_bad_values():
    with pytest.raises(ValueError):
        RewardConfig(scaling=0.0)
    with pytest.raises(ValueError):
        RewardConfig(turnover_penalty_in=-1.0)
    with pytest.raises(ValueError):
        RewardConfig(drawdown_penalty=-1.0)
    with pytest.raises(ValueError):
        RewardConfig(tail_quantile=0.75)
    with pytest.raises(ValueError):
        RewardConfig(tail_window=5)
    with pytest.raises(ValueError):
        RewardConfig(time_penalty=1.0, target_bars=0)
    with pytest.raises(ValueError):
        RewardConfig(ruin_threshold=1.0)
    with pytest.raises(ValueError):
        RewardConfig(net_floor=-1.0)
    with pytest.raises(ValueError):
        RewardConfig(net_floor=-0.5, net_ceiling=-0.6)
    assert RewardConfig().is_shaped is False
    assert RewardConfig().mode == "r0"
    assert RewardConfig(drawdown_penalty=1.0).mode == "r1_risk"
    assert RewardConfig(turnover_penalty_in=0.1).mode == "r2_cost_aware"


def test_base_reward_floors_near_ruin_and_caps_upside():
    env = make_env()
    reward = env._reward(0.01, 0.0)
    assert reward.base == pytest.approx(10.0 * np.log1p(0.01))
    assert reward.total == pytest.approx(reward.base)

    ruin = env._reward(-2.0, 0.0)
    assert ruin.base == pytest.approx(10.0 * np.log1p(-0.999))
    cap = env._reward(2.0, 0.0)
    assert cap.base == pytest.approx(10.0 * np.log1p(1.0))


def test_turnover_penalty_is_asymmetric():
    env = make_env(
        reward_config=RewardConfig(turnover_penalty_in=10.0, turnover_penalty_out=1.0)
    )
    assert env._reward(0.0, 0.0, target_delta=0.10).turnover == pytest.approx(-1.0)
    assert env._reward(0.0, 0.0, target_delta=-0.10).turnover == pytest.approx(-0.1)
    assert env._reward(0.0, 0.0, target_delta=0.0).turnover == 0.0


def test_drawdown_penalty_charges_level_and_duration():
    env = make_env(
        reward_config=RewardConfig(
            drawdown_penalty=10.0,
            drawdown_duration_penalty=2.0,
            dd_threshold=0.2,
        )
    )
    assert env._reward(0.0, 0.10).total == pytest.approx(0.0)
    first = env._reward(0.0, 0.30)
    assert first.drawdown == pytest.approx(-3.0)  # 10 * (0.30 - 0.20) + 2
    second = env._reward(0.0, 0.30)
    assert second.drawdown == pytest.approx(-3.0)
    assert env._reward(0.0, 0.05).drawdown == pytest.approx(0.0)
    assert env.drawdown_bars == 0


def test_trade_close_mae_and_time_are_charged_once():
    env = make_env(
        reward_config=RewardConfig(mae_penalty=10.0, time_penalty=1.0, target_bars=2)
    )
    env._credit_trade_close(-0.05, -0.10, 5)
    reward = env._reward(0.0, 0.0)
    assert reward.mae == pytest.approx(-1.0)
    assert reward.time == pytest.approx(-1.5)
    # The pending trade charge is consumed by exactly one bar.
    assert env._reward(0.0, 0.0).mae == 0.0


def test_trade_tail_uses_only_prior_trade_returns():
    env = make_env(
        reward_config=RewardConfig(tail_penalty=10.0, tail_window=20, tail_quantile=0.05)
    )
    env.trade_return_window.extend([-0.10] * 20)
    env._credit_trade_close(-0.15, 0.0, 2)
    reward = env._reward(0.0, 0.0)
    assert reward.tail == pytest.approx(-0.5)
    # The current trade was appended after the quantile was taken.
    assert len(env.trade_return_window) == 20
    assert env.trade_return_window[-1] == pytest.approx(-0.15)


def test_ruin_reward_and_episode_termination():
    env = make_env(reward_config=RewardConfig(ruin_penalty=5.0, ruin_threshold=0.1))
    assert env._reward(0.0, 0.0, ruined=True).ruin == pytest.approx(-5.0)

    env.reset(seed=0)
    env.cash = 50.0
    env.equity = 50.0
    _obs, reward, terminated, _truncated, info = env.step([0.0])
    assert terminated is True
    assert info["bankrupt"] is True
    assert info["reward_ruin"] == pytest.approx(-5.0)
    assert reward == pytest.approx(-5.0)


def test_trade_log_records_a_round_trip():
    frame = make_frame()
    frame["open"] = frame["close"].shift(1).fillna(frame["close"].iloc[0])
    featured = build_features(frame)
    env = BTCPositionEnv(
        featured,
        window=10,
        fee=0.0,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
    )
    env.reset(seed=0)
    entry_bar = env.t + 1
    env.step([1.0])
    exit_bar = env.t + 1
    env.step([0.0])
    trades = env.trade_log()
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["status"] == "closed"
    assert trade["exit_reason"] == "exit"
    assert trade["n_fills"] == 2
    assert trade["bars_held"] == 2
    assert trade["entry_date"] == env.dates[entry_bar]
    assert trade["exit_date"] == env.dates[exit_bar]
    assert trade["qty"] > 0.0
    assert trade["pnl"] == pytest.approx(
        trade["qty"] * (trade["exit_price"] - trade["entry_price"]), rel=1e-9
    )
    assert trade["mae"] <= 0.0
    assert trade["mfe"] >= 0.0


def test_history_marks_an_open_trade_at_the_last_close():
    env = make_env(
        fee=0.0,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
    )
    env.reset(seed=0)
    done = False
    while not done:
        _obs, _reward, terminated, truncated, _info = env.step([1.0])
        done = terminated or truncated
    trades = env.trade_log()
    assert len(trades) == 1
    assert trades.iloc[0]["status"] == "open"
    assert trades.iloc[0]["exit_reason"] == "episode_end"
    assert trades.iloc[0]["exit_price"] == pytest.approx(env.close[-1])


def test_history_contains_reward_components_that_sum_to_reward():
    env = make_env(
        fee=0.0,
        execution_config=ExecutionConfig(
            maker_fee=0.0, taker_fee=0.0, entry_order_type="market"
        ),
        reward_config=RewardConfig(turnover_penalty_in=0.2),
    )
    env.reset(seed=0)
    _obs, reward, _terminated, _truncated, _info = env.step([1.0])
    history = env.history()
    row = history.iloc[0]
    components = row[
        [
            "reward_base",
            "reward_turnover",
            "reward_drawdown",
            "reward_tail",
            "reward_mae",
            "reward_time",
            "reward_ruin",
        ]
    ].astype(float)
    assert components.sum() == pytest.approx(reward)
    assert row["reward"] == pytest.approx(reward)


def test_trade_metrics_handles_empty_and_wins():
    empty = trade_metrics(pd.DataFrame())
    assert empty["trades"] == 0
    assert empty["profit_factor"] is None

    trades = pd.DataFrame(
        {
            "pnl": [10.0, -5.0],
            "return_pct": [0.10, -0.05],
            "bars_held": [2, 4],
            "mae": [-0.02, -0.03],
            "mfe": [0.05, 0.01],
            "fees": [1.0, 1.0],
            "status": ["closed", "closed"],
        }
    )
    metrics = trade_metrics(trades)
    assert metrics["trades"] == 2
    assert metrics["win_rate"] == pytest.approx(0.5)
    assert metrics["profit_factor"] == pytest.approx(2.0)
    assert metrics["avg_bars_held"] == pytest.approx(3.0)


def test_block_bootstrap_is_seeded_and_reports_intervals():
    returns = pd.Series(np.random.default_rng(3).normal(0.0, 0.01, 200))
    a = block_bootstrap(returns, periods_per_year=365, n_boot=25, block_size=10, seed=7)
    b = block_bootstrap(returns, periods_per_year=365, n_boot=25, block_size=10, seed=7)
    assert a == b
    assert a["n_boot"] == 25
    assert a["block_size"] == 10
    for key in ("total_return", "sharpe", "max_drawdown"):
        assert a[key]["low"] <= a[key]["mean"] <= a[key]["high"]


class _DummyModel:
    def predict(self, obs, deterministic=True):
        return np.array([1.0], dtype=np.float32), None


def test_action_delay_shifts_first_execution():
    frame = build_features(make_frame())
    args = Namespace(
        window=10,
        fee=0.0,
        initial_cash=100_000.0,
        action_smoothing=1.0,
        rebalance_threshold=0.0,
        decision_interval=1,
        entry_order_type="market",
        maker_fee=0.0,
        taker_fee=0.0,
    )
    history, info, _trades = evaluate_policy(
        _DummyModel(), frame, args, ["ret1"], action_delay=2
    )
    assert history["fill_count"].iloc[0] == 0
    assert history["fill_count"].iloc[1] == 0
    assert history["fill_count"].iloc[2] >= 1
    assert info["avg_exposure"] > 0.0


def test_parse_seeds_and_reward_config():
    assert parse_seeds("1, 2,3") == [1, 2, 3]
    with pytest.raises(SystemExit):
        parse_seeds("1,1")

    args = Namespace(
        reward_turnover_in=0.3,
        reward_turnover_out=0.1,
        reward_drawdown_penalty=2.0,
        reward_tail_penalty=0.5,
        reward_tail_quantile=0.1,
        reward_tail_window=50,
        reward_mae_penalty=3.0,
        reward_time_penalty=1.0,
        reward_target_bars=8,
        reward_ruin_penalty=7.0,
        reward_ruin_threshold=0.2,
        reward_net_floor=-0.99,
        reward_net_ceiling=0.9,
    )
    cfg = build_reward_config(args)
    assert cfg.turnover_penalty_in == 0.3
    assert cfg.turnover_penalty_out == 0.1
    assert cfg.drawdown_penalty == 2.0
    assert cfg.tail_penalty == 0.5
    assert cfg.tail_quantile == 0.1
    assert cfg.tail_window == 50
    assert cfg.mae_penalty == 3.0
    assert cfg.time_penalty == 1.0
    assert cfg.target_bars == 8
    assert cfg.ruin_penalty == 7.0
    assert cfg.ruin_threshold == 0.2
    assert cfg.net_floor == -0.99
    assert cfg.net_ceiling == 0.9
    assert cfg.mode == "r2_cost_aware"
