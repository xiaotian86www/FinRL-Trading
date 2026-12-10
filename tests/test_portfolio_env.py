"""Cost and edge-case regressions for the vendored StockPortfolioEnv."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

STRATEGIES = Path(__file__).resolve().parents[1] / "src" / "strategies"
sys.path.insert(0, str(STRATEGIES))

from portfolio_env import StockPortfolioEnv  # noqa: E402


def _make_env(**overrides):
    dates = pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"])
    prices = {"A": [100.0, 110.0, 121.0, 121.0], "B": [100.0, 95.0, 95.0, 95.0]}
    cov = np.eye(2) * 0.04
    rows = []
    for d in dates:
        for t in ("A", "B"):
            rows.append({
                "date": d,
                "tic": t,
                "close": prices[t][dates.get_loc(d)],
                "cov_list": cov,
            })
    kwargs = dict(
        df=pd.DataFrame(rows),
        stock_dim=2,
        initial_amount=1e6,
        transaction_cost_pct=0.001,
        state_space=2,
        action_space=2,
        tech_indicator_list=[],
        k_eig=0,
        reward_mode="return",
    )
    kwargs.update(overrides)
    return StockPortfolioEnv(**kwargs)


def test_transaction_cost_and_drift():
    env = _make_env()
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))

    drift = 1 + 0.5 * 0.10 + 0.5 * (-0.05)
    expected_turnover = abs(0.5 - 0.5 * 1.10 / drift) + abs(0.5 - 0.5 * 0.95 / drift)
    expected_cost = 0.001 * expected_turnover
    expected_net = 0.025 - expected_cost
    mem = env.save_asset_memory()

    assert np.isclose(mem["turnover"].iloc[1], expected_turnover)
    assert np.isclose(mem["transaction_cost"].iloc[1], expected_cost)
    assert np.isclose(mem["gross_return"].iloc[1], 0.025)
    assert np.isclose(mem["daily_return"].iloc[1], expected_net)
    assert np.isclose(env.portfolio_value, 1e6 * (1 + expected_net))


def test_extreme_finite_actions_stay_finite():
    env = _make_env()
    weights = env.softmax_normalization(np.array([1e6, -1e6]))
    assert np.isfinite(weights).all()
    assert np.isclose(weights.sum(), 1.0)


def test_non_finite_actions_raise():
    env = _make_env()
    for bad in (np.nan, np.inf, -np.inf):
        try:
            env.softmax_normalization(np.array([bad, 0.0]))
        except ValueError:
            continue
        raise AssertionError(f"accepted non-finite action {bad}")


def test_render_returns_state():
    env = _make_env()
    assert env.render().shape == (2,)


if __name__ == "__main__":
    test_transaction_cost_and_drift()
    test_extreme_finite_actions_stay_finite()
    test_non_finite_actions_raise()
    test_render_returns_state()
    print("OK")
