"""Window-validation and adj_close regressions for scripts/rl_backtest.py."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.rl_backtest import benchmark_returns, load_prices, validate_windows  # noqa: E402


def test_overlap_rejected():
    try:
        validate_windows("2018-01-01", "2022-12-31", "2022-01-01", "2024-12-31")
    except SystemExit:
        return
    raise AssertionError("overlapping train/test windows were accepted")


def test_ordered_windows_pass():
    validate_windows("2018-01-01", "2022-12-31", "2023-01-01", "2024-12-31")


def test_load_prices_requires_adj_close():
    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
            "volume": [100],
        }
    )
    with patch.object(Path, "exists", return_value=True), patch(
        "scripts.rl_backtest.pd.read_csv", return_value=frame
    ):
        try:
            load_prices(Path("dummy"), ["AAA"])
        except ValueError as exc:
            assert "adj_close" in str(exc)
            return
    raise AssertionError("missing adj_close was accepted")


def test_load_prices_uses_adj_close():
    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "open": [10.0],
            "high": [10.0],
            "low": [10.0],
            "close": [10.0],
            "adj_close": [9.0],
            "volume": [100],
        }
    )
    with patch.object(Path, "exists", return_value=True), patch(
        "scripts.rl_backtest.pd.read_csv", return_value=frame
    ):
        df = load_prices(Path("dummy"), ["AAA"])
    assert df["close"].iloc[0] == 9
    assert df["adjcp"].iloc[0] == 9


def test_benchmark_requires_adj_close():
    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")],
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
            "volume": [100],
        }
    )
    with patch("scripts.rl_backtest.pd.read_csv", return_value=frame):
        try:
            benchmark_returns(Path("dummy"), pd.DatetimeIndex(["2024-01-02"]), "SPY")
        except ValueError as exc:
            assert "adj_close" in str(exc)
            return
    raise AssertionError("benchmark accepted a file without adj_close")


if __name__ == "__main__":
    test_overlap_rejected()
    test_ordered_windows_pass()
    test_load_prices_requires_adj_close()
    test_load_prices_uses_adj_close()
    test_benchmark_requires_adj_close()
    print("OK")
