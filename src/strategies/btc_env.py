"""Single-asset (BTC-USDT spot) position-sizing Gym environment.

The agent chooses a target fraction of equity to hold in BTC for the next
bar.  The remaining fraction stays in cash (USDT).  This is the smallest
honest spot model: long-only, no leverage, no shorting, fees charged on traded
notional.

Observation (1-D float32):
    window * n_features past features (oldest first) + current weight

Reward:
    log1p(net_return) * reward_scaling, where
    net_return = w_target * r_next - fee * |w_target - w_drift|

    r_next  = close[t+1] / close[t] - 1
    w_drift = w_prev * (1 + r_next) / (1 + w_prev * r_next)

Using the drifted weight means the fee is charged on the real rebalance trade,
not on the notional that simply moved with the price.

Everything here is causal: the observation at bar t uses bars <= t only, and
the action is applied to the t -> t+1 return.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from gymnasium import Env, spaces

TRADING_DAYS = 365  # crypto trades every day; used for annualisation only
MINUTES_PER_DAY = 1440


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(50.0)


DAILY_FEATURE_COLUMNS = [
    "ret1",
    "ret5",
    "ret20",
    "vol20",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "vol_z",
    "trend50",
    "dd30",
    "dow_sin",
    "dow_cos",
]

# Intraday features are anchored to wall-clock horizons (1h / 4h / 1d / 5d)
# instead of raw bar counts, so the same observation means the same thing at
# any bar size.  Time-of-day is included because crypto has a strong
# session/Asia-Europe-US rhythm that a day-of-week code alone cannot express.
INTRADAY_FEATURE_COLUMNS = [
    "ret1",
    "ret1h",
    "ret4h",
    "ret1d",
    "vol1d",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "vol_z",
    "trend5d",
    "dd1d",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
]

# Backwards-compatible alias: the daily feature set is the default.
FEATURE_COLUMNS = DAILY_FEATURE_COLUMNS


def periods_per_year(bar_minutes: int = 1440) -> int:
    """Number of bars in a 365-day crypto year for the given bar size."""
    if bar_minutes <= 0 or MINUTES_PER_DAY % bar_minutes != 0:
        raise ValueError(f"bar_minutes must divide {MINUTES_PER_DAY}, got {bar_minutes}")
    return int(round(TRADING_DAYS * MINUTES_PER_DAY / bar_minutes))


def feature_columns(bar_minutes: int = 1440) -> list[str]:
    """Feature set matching a bar size (daily for >= 1 day, intraday otherwise)."""
    if bar_minutes >= MINUTES_PER_DAY:
        return list(DAILY_FEATURE_COLUMNS)
    periods_per_year(bar_minutes)  # validate the bar size
    return list(INTRADAY_FEATURE_COLUMNS)


def build_features(frame: pd.DataFrame, bar_minutes: int = 1440) -> pd.DataFrame:
    """Attach causal features for the configured bar size.

    bar_minutes=1440 keeps the original daily feature set; smaller values use
    wall-clock intraday horizons.  Only bars up to and including each row are
    used.
    """
    if bar_minutes >= MINUTES_PER_DAY:
        return _build_daily_features(frame)
    return _build_intraday_features(frame, int(bar_minutes))


def _build_daily_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach causal daily features to an OHLCV frame.

    Parameters
    ----------
    frame : DataFrame with at least 'date', 'close' and 'volume'.
            Rows must be sorted by date (the loader enforces this).

    Returns
    -------
    DataFrame with 'date', 'close' and the feature columns, warm-up NaNs
    dropped.  No future information is used: every rolling window ends at the
    row's own date.
    """
    required = {"date", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {sorted(missing)}")
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if (df["close"] <= 0).any():
        raise ValueError("close must be strictly positive")

    close = df["close"].astype(float)
    log_close = np.log(close)
    ret1 = log_close.diff()
    df["ret1"] = ret1
    df["ret5"] = log_close.diff(5)
    df["ret20"] = log_close.diff(20)
    df["vol20"] = ret1.rolling(20, min_periods=20).std() * np.sqrt(TRADING_DAYS)
    df["rsi14"] = (_rsi(close, 14) - 50.0) / 50.0

    macd = _ema(close, 12) - _ema(close, 26)
    signal = _ema(macd, 9)
    df["macd_hist"] = (macd - signal) / close * 100.0

    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    upper = mid + 2.0 * std
    lower = mid - 2.0 * std
    df["bb_pctb"] = ((close - lower) / (upper - lower).replace(0.0, np.nan) - 0.5).clip(-0.5, 0.5)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14, min_periods=14).mean() / close * 100.0

    log_volume = np.log1p(df["volume"].astype(float))
    vol_mean = log_volume.rolling(20, min_periods=20).mean()
    vol_std = log_volume.rolling(20, min_periods=20).std()
    df["vol_z"] = ((log_volume - vol_mean) / vol_std.replace(0.0, np.nan)).clip(-5.0, 5.0)

    df["trend50"] = (close / close.rolling(50, min_periods=50).mean() - 1.0) * 100.0
    df["dd30"] = (close / close.rolling(30, min_periods=30).max() - 1.0) * 100.0

    dow = df["date"].dt.dayofweek.astype(float)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=DAILY_FEATURE_COLUMNS + ["close"])
    return df.reset_index(drop=True)


def _build_intraday_features(frame: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    """Causal features for sub-daily bars, using wall-clock horizons."""
    required = {"date", "close", "volume", "high", "low"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {sorted(missing)}")
    bars_per_day = int(round(MINUTES_PER_DAY / bar_minutes))
    bars_per_hour = max(1, int(round(60 / bar_minutes)))
    ppy = periods_per_year(bar_minutes)

    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if (df["close"] <= 0).any():
        raise ValueError("close must be strictly positive")

    close = df["close"].astype(float)
    log_close = np.log(close)
    ret1 = log_close.diff()
    df["ret1"] = ret1
    df["ret1h"] = log_close.diff(bars_per_hour)
    df["ret4h"] = log_close.diff(4 * bars_per_hour)
    df["ret1d"] = log_close.diff(bars_per_day)
    df["vol1d"] = ret1.rolling(bars_per_day, min_periods=bars_per_day).std() * np.sqrt(ppy)

    df["rsi14"] = (_rsi(close, 14) - 50.0) / 50.0
    macd = _ema(close, 12) - _ema(close, 26)
    signal = _ema(macd, 9)
    df["macd_hist"] = (macd - signal) / close * 100.0

    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std()
    upper = mid + 2.0 * std
    lower = mid - 2.0 * std
    df["bb_pctb"] = ((close - lower) / (upper - lower).replace(0.0, np.nan) - 0.5).clip(-0.5, 0.5)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14, min_periods=14).mean() / close * 100.0

    log_volume = np.log1p(df["volume"].astype(float))
    vol_mean = log_volume.rolling(bars_per_day, min_periods=bars_per_day).mean()
    vol_std = log_volume.rolling(bars_per_day, min_periods=bars_per_day).std()
    df["vol_z"] = ((log_volume - vol_mean) / vol_std.replace(0.0, np.nan)).clip(-5.0, 5.0)

    df["trend5d"] = (close / close.rolling(5 * bars_per_day, min_periods=5 * bars_per_day).mean() - 1.0) * 100.0
    df["dd1d"] = (close / close.rolling(bars_per_day, min_periods=bars_per_day).max() - 1.0) * 100.0

    minutes = df["date"].dt.hour * 60.0 + df["date"].dt.minute + df["date"].dt.second / 60.0
    tod = 2.0 * np.pi * minutes / MINUTES_PER_DAY
    df["tod_sin"] = np.sin(tod)
    df["tod_cos"] = np.cos(tod)
    dow = df["date"].dt.dayofweek.astype(float)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=INTRADAY_FEATURE_COLUMNS + ["close"])
    return df.reset_index(drop=True)


@dataclass
class FeatureScaler:
    """Z-score scaler fitted on the training window only.

    Fitting on train and reusing the statistics on test keeps the test
    observations free of look-ahead.  Constants are stored as plain lists so
    they can be written to JSON next to the model.
    """

    columns: list[str]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: list[str] | None = None) -> "FeatureScaler":
        cols = list(columns or FEATURE_COLUMNS)
        values = frame[cols].to_numpy(dtype=float)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=0)
        std = np.where((std < 1e-8) | ~np.isfinite(std), 1.0, std)
        return cls(cols, mean.tolist(), std.tolist())

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        values = out[self.columns].to_numpy(dtype=float)
        out[self.columns] = (values - np.asarray(self.mean)) / np.asarray(self.std)
        return out

    def to_dict(self) -> dict:
        return {"columns": self.columns, "mean": self.mean, "std": self.std}


def _format_bar_date(value) -> str:
    """Bar timestamp as text; daily bars keep the date-only form."""
    stamp = pd.Timestamp(value)
    if stamp.hour or stamp.minute or stamp.second:
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    return stamp.date().isoformat()


class BTCPositionEnv(Env):
    """Long-only BTC position sizing with fees.

    Parameters
    ----------
    df : DataFrame returned by build_features (already scaled or not; the env
         just consumes feature_cols).
    window : number of past rows in the observation.
    fee : per-leg fee rate on traded notional (0.001 = 10 bps).
    initial_cash : starting equity.
    reward_scaling : multiplier on log1p(net return).
    random_start / episode_length : training-time episode sampling.  With
        random_start=True each reset starts at a random bar and runs
        episode_length steps, which exposes PPO to many market regimes.
        Evaluation uses random_start=False and episode_length=None to walk the
        whole frame once.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        window: int = 10,
        fee: float = 0.001,
        initial_cash: float = 100_000.0,
        reward_scaling: float = 10.0,
        random_start: bool = False,
        episode_length: int | None = None,
        feature_cols: list[str] | None = None,
        action_smoothing: float = 1.0,
        rebalance_threshold: float = 0.0,
        decision_interval: int = 1,
    ):
        super().__init__()
        if df is None or len(df) == 0:
            raise ValueError("df must be a non-empty DataFrame")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not 0.0 <= fee < 0.1:
            raise ValueError(f"fee must be in [0, 0.1), got {fee}")
        if initial_cash <= 0:
            raise ValueError(f"initial_cash must be positive, got {initial_cash}")

        self.window = int(window)
        self.fee = float(fee)
        self.initial_cash = float(initial_cash)
        self.reward_scaling = float(reward_scaling)
        self.random_start = bool(random_start)
        self.episode_length = None if episode_length is None else int(episode_length)
        self.feature_cols = list(feature_cols or FEATURE_COLUMNS)
        if not 0.0 < action_smoothing <= 1.0:
            raise ValueError("action_smoothing must be in (0, 1]")
        self.action_smoothing = float(action_smoothing)
        # Intraday books are not rebalanced for tiny weight deviations:
        # without a deadband, policy noise alone can burn the fee budget.
        if not 0.0 <= rebalance_threshold < 1.0:
            raise ValueError("rebalance_threshold must be in [0, 1)")
        self.rebalance_threshold = float(rebalance_threshold)
        if int(decision_interval) < 1:
            raise ValueError("decision_interval must be >= 1")
        self.decision_interval = int(decision_interval)
        self._steps_since_decision = self.decision_interval

        self.df = df.reset_index(drop=True).copy()
        missing = set(self.feature_cols + ["date", "close"]) - set(self.df.columns)
        if missing:
            raise ValueError(f"df is missing columns: {sorted(missing)}")
        if len(self.df) < self.window + 3:
            raise ValueError(f"df too short for window={self.window}: {len(self.df)} rows")
        self.dates = pd.to_datetime(self.df["date"]).to_numpy()
        self.close = self.df["close"].to_numpy(dtype=float)
        self.features = self.df[self.feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(self.features).all():
            raise ValueError("feature matrix contains NaN/inf; run build_features first")

        # action = target BTC weight; cash weight is 1 - action
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        obs_dim = self.window * len(self.feature_cols) + 1
        # The pipeline z-scores features on the train split, but the env also
        # accepts raw features for tests/experiments, so do not cap the bound.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.start_t = self.window - 1
        # Valid action bars are start_t .. len(df)-2 (each needs close[t+1]);
        # step() increments t first, so t == len(df)-1 means the episode is over.
        self.end_t = len(self.df) - 1
        if self.end_t <= self.start_t:
            raise ValueError("not enough rows after the observation window")

        self.t = self.start_t
        self.episode_t0 = self.start_t
        self._steps_since_decision = self.decision_interval
        self.equity = self.initial_cash
        self.weight = 0.0
        self.returns: list[float] = []
        self.gross_returns: list[float] = []
        self.costs: list[float] = []
        self.turnovers: list[float] = []
        self.weights: list[float] = []
        self.record_dates: list[pd.Timestamp] = []
        self.equities: list[float] = []
        self.btc_returns: list[float] = []

    # ------------------------------------------------------------------ gym API
    def _obs(self) -> np.ndarray:
        rows = self.features[self.t - self.window + 1 : self.t + 1]
        obs = np.concatenate([rows.reshape(-1), np.array([self.weight], dtype=np.float32)])
        return obs.astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.random_start:
            max_start = self.end_t - (self.episode_length or 1)
            if max_start <= self.start_t:
                self.t = self.start_t
            else:
                self.t = int(self.np_random.integers(self.start_t, max_start + 1))
        else:
            self.t = self.start_t
        self.episode_t0 = self.t
        # A reset opens a new book, so the first step is a decision bar again.
        self._steps_since_decision = self.decision_interval
        self.equity = self.initial_cash
        self.weight = 0.0
        self.returns = []
        self.gross_returns = []
        self.costs = []
        self.turnovers = []
        self.weights = []
        self.record_dates = []
        self.equities = []
        self.btc_returns = []
        return self._obs(), {}

    def step(self, action):
        target = float(np.asarray(action, dtype=float).reshape(-1)[0])
        if not np.isfinite(target):
            raise ValueError("action contains NaN/inf")
        desired = float(np.clip(target, 0.0, 1.0))

        r_next = self.close[self.t + 1] / self.close[self.t] - 1.0
        w_prev = self.weight
        denominator = 1.0 + w_prev * r_next
        w_drift = w_prev * (1.0 + r_next) / denominator if denominator > 0 else w_prev
        # Execution constraint: move only a fraction of the way to the requested
        # weight each bar, which caps turnover and fee drag.
        # Trade only every decision_interval bars; between decisions the
        # position drifts with the market and incurs no fee. At 15m this is
        # the main lever against fee drag, because 10bps per leg dwarfs the
        # per-bar edge.
        self._steps_since_decision += 1
        if self._steps_since_decision >= self.decision_interval:
            self._steps_since_decision = 0
            # No-trade band: ignore small requested changes so policy noise
            # does not generate a fee. Compare with the request, not the
            # smoothed target, otherwise smoothing would hide a full exit.
            if abs(desired - w_drift) < self.rebalance_threshold:
                target = float(w_drift)
            else:
                target = float(w_prev + self.action_smoothing * (desired - w_prev))
        else:
            target = float(w_drift)
        turnover = abs(target - w_drift)
        cost = self.fee * turnover
        gross = target * r_next
        net = gross - cost
        self.equity *= 1.0 + net

        self.returns.append(net)
        self.gross_returns.append(gross)
        self.costs.append(cost)
        self.turnovers.append(turnover)
        self.weights.append(target)
        self.record_dates.append(self.dates[self.t + 1])
        self.equities.append(self.equity)
        self.btc_returns.append(r_next)
        self.weight = target
        self.t += 1

        terminated = self.t >= self.end_t
        truncated = (
            not terminated
            and self.episode_length is not None
            and self.t - self.episode_t0 >= self.episode_length
        )
        reward = float(np.log1p(max(net, -0.999999)) * self.reward_scaling)
        info = {
            "date": _format_bar_date(self.dates[self.t]),
            "equity": self.equity,
            "weight": target,
            "turnover": turnover,
            "cost": cost,
            "net_return": net,
            "gross_return": gross,
            "btc_return": r_next,
        }
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        return None

    # ------------------------------------------------------------- bookkeeping
    def history(self) -> pd.DataFrame:
        """Per-bar record of the last episode (dates are the return dates)."""
        return pd.DataFrame(
            {
                "date": self.record_dates,
                "equity": self.equities,
                "weight": self.weights,
                "bar_return": self.returns,
                "gross_return": self.gross_returns,
                "transaction_cost": self.costs,
                "turnover": self.turnovers,
                "btc_return": self.btc_returns,
            }
        )
