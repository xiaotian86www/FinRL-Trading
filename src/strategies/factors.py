"""Public, causal factor benchmarks for the single-asset BTC-USDT book.

Each factor maps an OHLCV frame to a *target BTC weight* in [0, 1] known at
the close of each bar.  The weight is decided on close[t] and, when passed to
the backtest's `simulate_target_weights`, earns the return of bar t+1, so
the definitions never use future data.  Warm-up bars default to cash (0.0).

The factors are deliberate single-asset, long-only adaptations of well-known
published factors; they are meant as horizontal baselines under the same fees
and execution timing as the RL policy, not as an exhaustive factor zoo.

Definitions (horizons are calendar days converted to bars at the chosen bar
size, so the economic horizon does not silently change with the timeframe):

* `ts_momentum` - time-series momentum (Moskowitz, Ooi & Pedersen 2012):
  long when the trailing 30-day return, skipping the latest day, is positive.
* `vol_managed` - volatility-managed portfolio (Moreira & Muir 2017):
  weight = min(1, 20% target vol / trailing 20-day realised vol).
* `vol_managed_momentum` - the same volatility target applied to the
  time-series momentum signal (Moreira & Muir's volatility-managed momentum).
* `short_reversal` - short-term reversal (Jegadeesh 1990; Lehmann 1990):
  long when the trailing 7-day return is negative.
* `max_return` - MAX / lottery-demand factor (Bali, Cakici & Whitelaw
  2011): long when the trailing 20-day maximum daily return is below its
  trailing 1-year median.
* `donchian` - Donchian channel breakout (Turtle trend rule): enter long
  when close breaks the prior 20-day high, exit when it breaks the prior
  10-day low.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:  # package import
    from .btc_env import periods_per_year
except ImportError:  # scripts/tests add src/strategies to sys.path
    from btc_env import periods_per_year

FACTOR_SPECS: dict[str, str] = {
    "ts_momentum": (
        "Time-series momentum (Moskowitz, Ooi & Pedersen 2012): long when the "
        "trailing 30-day return, skipping the latest day, is positive."
    ),
    "vol_managed": (
        "Volatility-managed portfolio (Moreira & Muir 2017): weight = "
        "min(1, 20% target vol / trailing 20-day realised vol)."
    ),
    "vol_managed_momentum": (
        "Volatility-managed time-series momentum (Moreira & Muir 2017 applied "
        "to TSMOM): the TSMOM long signal scaled by the same volatility target."
    ),
    "short_reversal": (
        "Short-term reversal (Jegadeesh 1990; Lehmann 1990): long when the "
        "trailing 7-day return is negative."
    ),
    "max_return": (
        "MAX / lottery-demand factor (Bali, Cakici & Whitelaw 2011): long when "
        "the trailing 20-day maximum daily return is below its trailing 1-year "
        "median."
    ),
    "donchian": (
        "Donchian channel breakout (Turtle trend rule): long when close breaks "
        "the prior 20-day high, exit when close breaks the prior 10-day low."
    ),
}
FACTOR_NAMES = tuple(FACTOR_SPECS)

# Default horizons in calendar days.  Components convert these to bars with
# bars_per_day = 1440 / bar_minutes, so 30 days means 30 days on every timeframe.
MOMENTUM_LOOKBACK_DAYS = 30
MOMENTUM_SKIP_DAYS = 1
VOL_WINDOW_DAYS = 20
VOL_TARGET_ANNUAL = 0.20
REVERSAL_LOOKBACK_DAYS = 7
MAX_LOOKBACK_DAYS = 20
MAX_MEDIAN_DAYS = 252
DONCHIAN_ENTRY_DAYS = 20
DONCHIAN_EXIT_DAYS = 10


def _bars(days: int, bars_per_day: int) -> int:
    return max(1, int(round(days * bars_per_day)))


def _prepared(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "close", "high", "low", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"factor frame is missing columns: {sorted(missing)}")
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if (out["close"] <= 0).any():
        raise ValueError("close must be strictly positive")
    return out


def _days_per_year(bar_minutes: int) -> int:
    return periods_per_year(bar_minutes)


def _ts_momentum(frame: pd.DataFrame, bars_per_day: int) -> pd.Series:
    close = frame["close"].astype(float)
    lookback = _bars(MOMENTUM_LOOKBACK_DAYS, bars_per_day)
    skip = _bars(MOMENTUM_SKIP_DAYS, bars_per_day)
    momentum = close.shift(skip) / close.shift(skip + lookback) - 1.0
    return (momentum > 0.0).astype(float)


def _realised_vol(frame: pd.DataFrame, bar_minutes: int, bars_per_day: int) -> pd.Series:
    close = frame["close"].astype(float)
    ret = np.log(close).diff()
    window = _bars(VOL_WINDOW_DAYS, bars_per_day)
    return ret.rolling(window, min_periods=window).std() * np.sqrt(_days_per_year(bar_minutes))


def _vol_scale(frame: pd.DataFrame, bar_minutes: int, bars_per_day: int) -> pd.Series:
    vol = _realised_vol(frame, bar_minutes, bars_per_day)
    return (VOL_TARGET_ANNUAL / vol.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0)


def _vol_managed(frame: pd.DataFrame, bar_minutes: int, bars_per_day: int) -> pd.Series:
    return _vol_scale(frame, bar_minutes, bars_per_day)


def _vol_managed_momentum(frame: pd.DataFrame, bar_minutes: int, bars_per_day: int) -> pd.Series:
    return _ts_momentum(frame, bars_per_day) * _vol_scale(frame, bar_minutes, bars_per_day)


def _short_reversal(frame: pd.DataFrame, bars_per_day: int) -> pd.Series:
    close = frame["close"].astype(float)
    lookback = _bars(REVERSAL_LOOKBACK_DAYS, bars_per_day)
    past = close / close.shift(lookback) - 1.0
    return (past < 0.0).astype(float)


def _max_return(frame: pd.DataFrame, bars_per_day: int) -> pd.Series:
    """Low-MAX lottery-demand timing signal, mapped conservatively to bars."""
    daily_close = (
        frame.set_index("date")["close"].astype(float).resample("1D").last().dropna()
    )
    daily_ret = daily_close.pct_change()
    max_lookback = _bars(MAX_LOOKBACK_DAYS, bars_per_day) // bars_per_day
    median_lookback = _bars(MAX_MEDIAN_DAYS, bars_per_day) // bars_per_day
    rolling_max = daily_ret.rolling(max_lookback, min_periods=max_lookback).max()
    rolling_median = rolling_max.rolling(median_lookback, min_periods=median_lookback).median()
    signal = (rolling_max < rolling_median).astype(float)
    # A day's signal is only known once that day closes, so apply it from the
    # following day on; bars of the current day must not see it.
    signal = signal.shift(1)
    mapped = signal.reindex(frame["date"].dt.normalize())
    mapped.index = frame.index
    return mapped.fillna(0.0).astype(float)


def _donchian(frame: pd.DataFrame, bars_per_day: int) -> pd.Series:
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    close = frame["close"].astype(float).to_numpy()
    entry = _bars(DONCHIAN_ENTRY_DAYS, bars_per_day)
    exit_ = _bars(DONCHIAN_EXIT_DAYS, bars_per_day)
    upper = high.shift(1).rolling(entry, min_periods=entry).max().to_numpy()
    lower = low.shift(1).rolling(exit_, min_periods=exit_).min().to_numpy()
    weights = np.zeros(len(frame), dtype=float)
    state = 0.0
    for i in range(len(frame)):
        if state == 0.0:
            if np.isfinite(upper[i]) and close[i] > upper[i]:
                state = 1.0
        else:
            if np.isfinite(lower[i]) and close[i] < lower[i]:
                state = 0.0
        weights[i] = state
    return pd.Series(weights, index=frame.index)


def factor_targets(name: str, frame: pd.DataFrame, bar_minutes: int = 1440) -> pd.Series:
    """Return the causal target-weight series for one public factor.

    The result is aligned to the input rows (sorted by date), lies in [0, 1],
    contains no NaN after warm-up and is guaranteed to use only data at or
    before each row.
    """
    if name not in FACTOR_SPECS:
        raise ValueError(f"unknown factor {name!r}; valid factors: {list(FACTOR_NAMES)}")
    bar_minutes = int(bar_minutes)
    if bar_minutes <= 0 or 1440 % bar_minutes != 0:
        raise ValueError(f"bar_minutes must divide 1440, got {bar_minutes}")
    periods_per_year(bar_minutes)  # validate
    frames = _prepared(frame)
    bars_per_day = 1440 // bar_minutes

    if name == "ts_momentum":
        signal = _ts_momentum(frames, bars_per_day)
    elif name == "vol_managed":
        signal = _vol_managed(frames, bar_minutes, bars_per_day)
    elif name == "vol_managed_momentum":
        signal = _vol_managed_momentum(frames, bar_minutes, bars_per_day)
    elif name == "short_reversal":
        signal = _short_reversal(frames, bars_per_day)
    elif name == "max_return":
        signal = _max_return(frames, bars_per_day)
    elif name == "donchian":
        signal = _donchian(frames, bars_per_day)
    else:  # pragma: no cover - kept for future factors
        raise ValueError(f"factor {name!r} has no implementation")

    signal = pd.Series(signal, index=frames.index, name=name).replace([np.inf, -np.inf], np.nan)
    signal = signal.fillna(0.0).clip(lower=0.0, upper=1.0)
    return signal.astype(float)
