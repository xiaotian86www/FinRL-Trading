"""Single-asset (BTC-USDT spot) position-sizing Gym environment.

The agent chooses a target fraction of equity to hold in BTC for the next
bar.  The remaining fraction stays in cash (USDT).  This is the smallest
honest spot model: long-only, no leverage, no shorting, fees charged on traded
notional.

Observation (1-D float32):
    window * n_features past features (oldest first) + current weight

Reward:
    scaling * log1p(clip(net_return, net_floor, net_ceiling)), where
    net_return = equity[t+1] / equity[t] - 1.  RewardConfig can additionally
    charge asymmetric turnover, drawdown level/duration, trade-close MAE/time,
    trade-return tail, and ruin terms; see reward.py for the decomposition.

The action is a target weight.  An :class:`OrderEngine` turns it into a
limit entry, market reduction or protective stop, matched against the next
OHLC bar; fees are charged when a fill occurs.

Everything here is causal: the observation at bar t uses bars <= t only, and
orders decided at close[t] are matched on bar t+1.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from gymnasium import Env, spaces

try:  # package import
    from .execution import EPS, ExecutionConfig, Fill, Order, OrderEngine
    from .reward import RewardBreakdown, RewardConfig
except ImportError:  # top-level import used by scripts and tests
    from execution import EPS, ExecutionConfig, Fill, Order, OrderEngine
    from reward import RewardBreakdown, RewardConfig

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


# One feature registry for every bar size.  Every numeric suffix counts bars
# (ret5 = five-bar log return, dist_sma50 = 50-bar SMA distance, vol20 =
# 20-bar return standard deviation).  No feature encodes minutes or days, so
# the same name means the same number of bars on 1m, 15m, 1h or 1d data.
FEATURE_COLUMNS = [
    "ret1",
    "ret4",
    "ret16",
    "ret96",
    "ret5",
    "ret20",
    "vol96",
    "vol20",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "dist_sma480",
    "dist_sma50",
    "dist_sma5",
    "dist_sma20",
    "dist_sma100",
    "dd96",
    "dd30",
    "dd20",
    "vol_z",
    "dist_upper10",
    "dist_lower10",
    "dist_upper20",
    "dist_lower20",
    "channel_width20",
    "trend_align1",
    "trend_align2",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
    "taker_imb",
    "taker_imb_20",
]

POSITION_FEATURE_COLUMNS = [
    "in_position",
    "bars_since_entry",
    "unrealized_return",
    "mfe",
    "mae",
    "giveback",
    "drawdown_from_peak",
]


def position_feature_values(
    *,
    in_position: bool,
    bars_since_entry: int,
    entry_price: float,
    close_price: float,
    mfe: float,
    mae: float,
    direction: int = 1,
) -> dict[str, float]:
    """Raw (unclipped) position-exit features for a long (+1) or short (-1) trade.

    mfe is the best favorable excursion (>= 0) and mae the worst adverse
    excursion (<= 0), both measured as returns in the trade direction.
    drawdown_from_peak is the signed return from the best favorable price.
    """
    values = {name: 0.0 for name in POSITION_FEATURE_COLUMNS}
    if not in_position or entry_price <= 0.0 or close_price <= 0.0:
        return values
    direction = 1 if direction >= 0 else -1
    unrealized = direction * (close_price / entry_price - 1.0)
    mfe = max(0.0, float(mfe))
    mae = min(0.0, float(mae))
    best_price = entry_price * (1.0 + direction * mfe)
    retrace = direction * (close_price / best_price - 1.0) if best_price > 0.0 else 0.0
    values.update(
        {
            "in_position": 1.0,
            "bars_since_entry": max(0.0, float(bars_since_entry)) / 120.0,
            "unrealized_return": unrealized * 10.0,
            "mfe": mfe * 10.0,
            "mae": mae * 10.0,
            "giveback": (mfe - unrealized) * 10.0,
            "drawdown_from_peak": retrace * 10.0,
        }
    )
    return values


def periods_per_year(bar_minutes: int = 1440) -> int:
    """Number of bars in a 365-day crypto year for the given bar size."""
    if bar_minutes <= 0 or MINUTES_PER_DAY % bar_minutes != 0:
        raise ValueError(f"bar_minutes must divide {MINUTES_PER_DAY}, got {bar_minutes}")
    return int(round(TRADING_DAYS * MINUTES_PER_DAY / bar_minutes))


def _select_feature_columns(canonical: list[str], columns: list[str] | str | None) -> list[str]:
    """Validate a requested feature subset against the canonical set."""
    if columns is None:
        return list(canonical)
    if isinstance(columns, str):
        requested = [name.strip() for name in columns.split(",") if name.strip()]
        if not requested:
            raise ValueError("columns selected no feature columns")
    else:
        requested = [str(name).strip() for name in columns if str(name).strip()]
    unknown = [name for name in requested if name not in canonical]
    if unknown:
        raise ValueError(f"unknown feature column(s) {unknown}; valid features: {canonical}")
    duplicates = sorted({name for name in requested if requested.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate feature column(s) {duplicates}")
    return requested


def _select_output_columns(
    df: pd.DataFrame, canonical: list[str], selected: list[str]
) -> pd.DataFrame:
    """Keep the raw columns plus the requested features, in the requested order."""
    keep = [name for name in df.columns if name not in canonical]
    keep += list(selected)
    return df[keep].reset_index(drop=True)


def _slice_requested_window(
    df: pd.DataFrame,
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
) -> pd.DataFrame:
    """Return the rows in [start, end), rejecting windows the frame cannot warm up."""
    if start is not None:
        lo = pd.Timestamp(start)
        sliced = df.loc[df["date"] >= lo]
        if sliced.empty:
            raise ValueError(f"no usable bars at or after the requested start {lo}")
        earliest = sliced["date"].iloc[0]
        if earliest > lo:
            step = df["date"].diff().dropna().median() if len(df) > 1 else pd.Timedelta(0)
            if earliest - lo > step:
                raise ValueError(
                    f"frame does not reach back far enough for start={lo}: earliest usable bar "
                    f"is {earliest}; pass the history before start so the indicators can warm up"
                )
        df = sliced
    if end is not None:
        df = df.loc[df["date"] < pd.Timestamp(end)]
    return df.reset_index(drop=True)


def build_features(
    frame: pd.DataFrame,
    columns: list[str] | str | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Attach causal bar-count features; the bar size is the caller choice.

    Every indicator aggregates a fixed number of bars, so the same registry
    works unchanged on minute or daily data.  columns restricts which features
    are computed and returned (a comma separated string is accepted for CLI
    convenience).  Unselected features are not built at all, so the sample
    starts at the warm-up of the selected columns only.  An explicit empty
    list disables market features and returns the raw frame.

    start and end bound the returned bars as [start, end): pass the window you
    want features for, while the frame still carries the earlier history the
    indicators need.
    """
    selected = _select_feature_columns(FEATURE_COLUMNS, columns)
    return _build_features(frame, selected, start, end)


def _true_range(df: pd.DataFrame, close: pd.Series) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def _volume_z(volume: pd.Series, window: int) -> pd.Series:
    log_volume = np.log1p(volume.astype(float))
    mean = log_volume.rolling(window, min_periods=window).mean()
    std = log_volume.rolling(window, min_periods=window).std()
    return ((log_volume - mean) / std.replace(0.0, np.nan)).clip(-5.0, 5.0)


def _build_features(
    frame: pd.DataFrame,
    selected: list[str],
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
) -> pd.DataFrame:
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {sorted(missing)}")
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if (df["close"] <= 0).any():
        raise ValueError("close must be strictly positive")

    wanted = set(selected)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)
    log_close = np.log(close)
    log_ret = log_close.diff()

    for window in (1, 4, 5, 16, 20, 96):
        name = f"ret{window}"
        if name in wanted:
            df[name] = log_close.diff(window)
    for window in (20, 96):
        name = f"vol{window}"
        if name in wanted:
            df[name] = log_ret.rolling(window, min_periods=window).std()
    if "vol_z" in wanted:
        df["vol_z"] = _volume_z(volume, 20)
    if "rsi14" in wanted:
        df["rsi14"] = (_rsi(close, 14) - 50.0) / 50.0
    if "macd_hist" in wanted:
        macd = _ema(close, 12) - _ema(close, 26)
        signal = _ema(macd, 9)
        df["macd_hist"] = (macd - signal) / close * 100.0
    if "bb_pctb" in wanted:
        mid = close.rolling(20, min_periods=20).mean()
        std = close.rolling(20, min_periods=20).std()
        upper = mid + 2.0 * std
        lower = mid - 2.0 * std
        df["bb_pctb"] = ((close - lower) / (upper - lower).replace(0.0, np.nan) - 0.5).clip(-0.5, 0.5)
    if "atr14" in wanted:
        true_range = _true_range(df, close)
        df["atr14"] = true_range.rolling(14, min_periods=14).mean() / close * 100.0

    if {"dist_upper20", "dist_lower20", "channel_width20"} & wanted:
        window = 20
        upper20 = high.shift(1).rolling(window, min_periods=window).max() if {"dist_upper20", "channel_width20"} & wanted else None
        lower20 = low.shift(1).rolling(window, min_periods=window).min() if {"dist_lower20", "channel_width20"} & wanted else None
        if "dist_upper20" in wanted:
            df["dist_upper20"] = (close / upper20 - 1.0) * 100.0
        if "dist_lower20" in wanted:
            df["dist_lower20"] = (close / lower20 - 1.0) * 100.0
        if "channel_width20" in wanted:
            df["channel_width20"] = (upper20 - lower20) / close * 100.0
    if {"dist_upper10", "dist_lower10"} & wanted:
        window = 10
        if "dist_upper10" in wanted:
            df["dist_upper10"] = (close / high.shift(1).rolling(window, min_periods=window).max() - 1.0) * 100.0
        if "dist_lower10" in wanted:
            df["dist_lower10"] = (close / low.shift(1).rolling(window, min_periods=window).min() - 1.0) * 100.0

    sma_by_window: dict[int, pd.Series] = {}
    for window in (5, 20, 50, 100, 480):
        name = f"dist_sma{window}"
        if name in wanted:
            sma_by_window[window] = close.rolling(window, min_periods=window).mean()
            df[name] = (close / sma_by_window[window] - 1.0) * 100.0
    if {"trend_align1", "trend_align2"} & wanted:
        for window in (20, 50, 100):
            if window not in sma_by_window:
                sma_by_window[window] = close.rolling(window, min_periods=window).mean()
        if "trend_align1" in wanted:
            df["trend_align1"] = (sma_by_window[20] / sma_by_window[50] - 1.0) * 100.0
        if "trend_align2" in wanted:
            df["trend_align2"] = (sma_by_window[50] / sma_by_window[100] - 1.0) * 100.0

    for name in ("dd20", "dd30", "dd96"):
        if name in wanted:
            window = int(name[2:])
            df[name] = (close / close.rolling(window, min_periods=window).max() - 1.0) * 100.0

    if {"tod_sin", "tod_cos"} & wanted:
        minutes = df["date"].dt.hour * 60.0 + df["date"].dt.minute + df["date"].dt.second / 60.0
        tod = 2.0 * np.pi * minutes / MINUTES_PER_DAY
        if "tod_sin" in wanted:
            df["tod_sin"] = np.sin(tod)
        if "tod_cos" in wanted:
            df["tod_cos"] = np.cos(tod)
    if {"dow_sin", "dow_cos"} & wanted:
        dow = df["date"].dt.dayofweek.astype(float)
        if "dow_sin" in wanted:
            df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        if "dow_cos" in wanted:
            df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    if {"taker_imb", "taker_imb_20"} & wanted:
        if "taker_buy_base_volume" in df.columns:
            taker = df["taker_buy_base_volume"].astype(float)
        else:
            taker = volume * 0.5
        ratio = (taker / volume.replace(0.0, np.nan) - 0.5).fillna(0.0).clip(-0.5, 0.5)
        if "taker_imb" in wanted:
            df["taker_imb"] = ratio
        if "taker_imb_20" in wanted:
            df["taker_imb_20"] = ratio.rolling(20, min_periods=20).mean()

    present = [name for name in selected if name in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=present + ["close"])
    df = _slice_requested_window(df, start, end)
    return _select_output_columns(df, FEATURE_COLUMNS, selected)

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
        cols = [name for name in FEATURE_COLUMNS if name in frame.columns] if columns is None else list(columns)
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
    fee : default maker and taker fee rate on traded notional (0.001 = 10 bps).
    initial_cash : starting equity.
    execution_config : order rules and fees; defaults to `fee` for both sides.
    reward_config : reward coefficients; see reward.RewardConfig.  The default
        keeps all optional penalties off but floors net returns near -1.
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
        reward_config: RewardConfig | None = None,
        random_start: bool = False,
        episode_length: int | None = None,
        feature_cols: list[str] | None = None,
        action_smoothing: float = 1.0,
        rebalance_threshold: float = 0.0,
        decision_interval: int = 1,
        execution_config: ExecutionConfig | None = None,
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
        self.reward_config = reward_config or RewardConfig()
        self.random_start = bool(random_start)
        self.episode_length = None if episode_length is None else int(episode_length)
        if feature_cols is None:
            requested_cols = [name for name in FEATURE_COLUMNS if name in df.columns]
        else:
            requested_cols = list(feature_cols)
        self.position_feature_cols = [name for name in requested_cols if name in POSITION_FEATURE_COLUMNS]
        self.feature_cols = [name for name in requested_cols if name not in POSITION_FEATURE_COLUMNS]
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
        ohlc_missing = {"open", "high", "low", "volume"} - set(self.df.columns)
        if ohlc_missing:
            raise ValueError(f"orders execution requires OHLCV columns; missing {sorted(ohlc_missing)}")
        self.dates = pd.to_datetime(self.df["date"]).to_numpy()
        self.close = self.df["close"].to_numpy(dtype=float)
        self.open = self.df["open"].to_numpy(dtype=float)
        self.high = self.df["high"].to_numpy(dtype=float)
        self.low = self.df["low"].to_numpy(dtype=float)
        self.volume = self.df["volume"].to_numpy(dtype=float)
        self.execution_config = execution_config or ExecutionConfig(
            maker_fee=self.fee, taker_fee=self.fee
        )
        self.engine = OrderEngine(self.execution_config)
        self.features = self.df[self.feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(self.features).all():
            raise ValueError("feature matrix contains NaN/inf; run build_features first")

        # action = target BTC weight; cash weight is 1 - action
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        obs_dim = self.window * len(self.feature_cols) + 1 + len(self.position_feature_cols)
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
        self.drawdowns: list[float] = []
        self.rewards: list[float] = []
        self.reward_bases: list[float] = []
        self.reward_turnovers: list[float] = []
        self.reward_drawdowns: list[float] = []
        self.reward_tails: list[float] = []
        self.reward_maes: list[float] = []
        self.reward_times: list[float] = []
        self.reward_ruins: list[float] = []
        self.peak_equity = self.initial_cash
        self.drawdown_bars = 0
        self.trade_return_window: deque[float] = deque(
            maxlen=self.reward_config.tail_window
        )
        self._trade_reward_pending = {"mae": 0.0, "time": 0.0, "tail": 0.0}
        self._reset_execution_book()
        self._reset_trade_book()

    # ------------------------------------------------------------------ gym API
    def _reset_execution_book(self) -> None:
        """Reset the cash/BTC book and the per-bar execution records."""
        self.cash = self.initial_cash
        self.btc_qty = 0.0
        self.avg_entry = 0.0
        self.realized_pnl = 0.0
        self.cashs: list[float] = []
        self.btc_qtys: list[float] = []
        self.avg_entries: list[float] = []
        self.realized_pnls: list[float] = []
        self.unrealized_pnls: list[float] = []
        self.fill_counts: list[int] = []
        self.maker_fees: list[float] = []
        self.taker_fees: list[float] = []
        self.engine.reset()

    def _reset_trade_book(self) -> None:
        """Clear the round-trip trade log (a trade = one continuous long)."""
        self.trades: list[dict] = []
        self._trade: dict | None = None
        self._next_trade_id = 1
        self._trade_reward_pending = {"mae": 0.0, "time": 0.0, "tail": 0.0}

    def _close_trade(self, mark_price: float, bar_index: int, reason: str, *, mark: bool = False) -> None:
        trade = self._trade
        if trade is None or trade["qty_bought"] <= EPS:
            self._trade = None
            return
        qty_open = max(0.0, trade["qty_bought"] - trade["qty_sold"])
        if mark and qty_open > 0.0:
            trade["cash_in"] += qty_open * mark_price
            trade["qty_sold"] += qty_open
            trade["exit_notional"] += qty_open * mark_price
            status = "open"
        else:
            status = "closed"
        pnl = trade["cash_in"] - trade["cash_out"]
        qty_bought = trade["qty_bought"]
        qty_sold = trade["qty_sold"]
        trade_return = pnl / trade["cash_out"] if trade["cash_out"] > EPS else 0.0
        bars_held = max(1, bar_index - trade["entry_bar"] + 1)
        self.trades.append(
            {
                "trade_id": trade["trade_id"],
                "status": status,
                "entry_date": trade["entry_date"],
                "exit_date": self.dates[bar_index],
                "entry_price": trade["entry_notional"] / qty_bought,
                "exit_price": trade["exit_notional"] / qty_sold if qty_sold > EPS else mark_price,
                "qty": qty_bought,
                "pnl": pnl,
                "return_pct": trade_return,
                "fees": trade["fees"],
                "bars_held": bars_held,
                "mae": trade["mae"],
                "mfe": trade["mfe"],
                "n_fills": trade["n_fills"],
                "exit_reason": reason,
            }
        )
        self._trade = None
        if not mark:
            self._credit_trade_close(trade_return, float(trade["mae"]), bars_held)

    def _credit_trade_close(
        self, trade_return: float, mae: float, bars_held: int
    ) -> None:
        """Charge path/Tail terms once, on the bar a round trip closes."""
        cfg = self.reward_config
        mae_pen = -cfg.mae_penalty * max(0.0, -float(mae))
        time_pen = 0.0
        if cfg.time_penalty > 0.0:
            time_pen = -cfg.time_penalty * max(
                0.0, float(bars_held - cfg.target_bars)
            ) / float(cfg.target_bars)
        tail_pen = 0.0
        if cfg.tail_penalty > 0.0 and len(self.trade_return_window) >= min(
            20, cfg.tail_window
        ):
            threshold = float(
                np.quantile(np.asarray(self.trade_return_window), cfg.tail_quantile)
            )
            tail_pen = -cfg.tail_penalty * max(0.0, threshold - float(trade_return))
        self.trade_return_window.append(float(trade_return))
        self._trade_reward_pending["mae"] += mae_pen
        self._trade_reward_pending["time"] += time_pen
        self._trade_reward_pending["tail"] += tail_pen

    def _update_trade_excursion(self, low: float, high: float) -> None:
        trade = self._trade
        if trade is None or trade["qty_bought"] <= EPS:
            return
        entry = trade["entry_notional"] / trade["qty_bought"]
        if entry <= 0.0:
            return
        direction = int(trade.get("direction", 1))
        if direction >= 0:
            trade["mae"] = min(trade["mae"], low / entry - 1.0)
            trade["mfe"] = max(trade["mfe"], high / entry - 1.0)
        else:
            trade["mae"] = min(trade["mae"], -(high / entry - 1.0))
            trade["mfe"] = max(trade["mfe"], -(low / entry - 1.0))

    def _apply_fill(self, fill: Fill, bar_index: int) -> None:
        """Apply one full fill to cash, BTC quantity and average entry."""
        qty = float(fill.qty)
        if qty <= 0.0:
            return
        if fill.side == "buy":
            cost = qty * fill.price + fill.fee
            if cost > self.cash:
                # Numerical safety only; the engine already sizes against cash.
                scale = self.cash / cost if cost > 0.0 else 0.0
                qty *= scale
                fill.qty = qty
                fill.fee *= scale
                cost = qty * fill.price + fill.fee
            if qty <= 0.0:
                return
            prev_qty = self.btc_qty
            new_qty = prev_qty + qty
            self.avg_entry = (
                (self.avg_entry * prev_qty + fill.price * qty + fill.fee) / new_qty
                if new_qty > 0.0
                else 0.0
            )
            self.btc_qty = new_qty
            self.cash -= cost
            if self._trade is None:
                self._trade = {
                    "trade_id": self._next_trade_id,
                    "direction": 1,
                    "entry_date": self.dates[bar_index],
                    "entry_bar": bar_index,
                    "entry_notional": 0.0,
                    "entry_fee": 0.0,
                    "exit_notional": 0.0,
                    "exit_fee": 0.0,
                    "cash_out": 0.0,
                    "cash_in": 0.0,
                    "qty_bought": 0.0,
                    "qty_sold": 0.0,
                    "fees": 0.0,
                    "mae": 0.0,
                    "mfe": 0.0,
                    "n_fills": 0,
                }
                self._next_trade_id += 1
            trade = self._trade
            trade["entry_notional"] += qty * fill.price
            trade["entry_fee"] += fill.fee
            trade["cash_out"] += cost
            trade["qty_bought"] += qty
            trade["fees"] += fill.fee
            trade["n_fills"] += 1
        else:
            original_qty = qty
            qty = min(qty, self.btc_qty)
            if qty <= 0.0:
                return
            if qty < original_qty:
                fill.qty = qty
                fill.fee *= qty / original_qty
            proceeds = qty * fill.price - fill.fee
            self.realized_pnl += (fill.price - self.avg_entry) * qty - fill.fee
            self.cash += proceeds
            self.btc_qty -= qty
            if self._trade is not None:
                trade = self._trade
                trade["exit_notional"] += qty * fill.price
                trade["exit_fee"] += fill.fee
                trade["cash_in"] += proceeds
                trade["qty_sold"] += qty
                trade["fees"] += fill.fee
                trade["n_fills"] += 1
            if self.btc_qty <= EPS:
                self.btc_qty = 0.0
                self.avg_entry = 0.0
                self._close_trade(fill.price, bar_index, fill.tag)

    def _position_features(self) -> np.ndarray:
        if not self.position_feature_cols:
            return np.zeros(0, dtype=np.float32)
        trade = self._trade
        in_position = trade is not None and self.btc_qty > EPS and trade["qty_bought"] > EPS
        if not in_position:
            return np.zeros(len(self.position_feature_cols), dtype=np.float32)
        entry_price = float(trade["entry_notional"] / trade["qty_bought"])
        close_now = float(self.close[self.t])
        bars = int(self.t) - int(trade["entry_bar"])
        values = position_feature_values(
            in_position=True,
            bars_since_entry=bars,
            entry_price=entry_price,
            close_price=close_now,
            mfe=float(trade["mfe"]),
            mae=float(trade["mae"]),
            direction=int(trade.get("direction", 1)),
        )
        raw = np.array([values[name] for name in self.position_feature_cols], dtype=np.float64)
        return np.clip(raw, -20.0, 20.0).astype(np.float32)
    def _obs(self) -> np.ndarray:
        rows = self.features[self.t - self.window + 1 : self.t + 1]
        parts = [rows.reshape(-1), np.array([self.weight], dtype=np.float32)]
        if self.position_feature_cols:
            parts.append(self._position_features())
        return np.concatenate(parts).astype(np.float32)

    def _reward(
        self,
        net: float,
        drawdown: float,
        *,
        target_delta: float = 0.0,
        ruined: bool = False,
    ) -> RewardBreakdown:
        """Decompose one bar's reward into base, cost, path and ruin terms."""
        cfg = self.reward_config
        clipped = float(np.clip(net, cfg.net_floor, cfg.net_ceiling))
        base = cfg.scaling * float(np.log1p(clipped))

        turnover = 0.0
        if target_delta > 0.0:
            turnover = -cfg.turnover_penalty_in * target_delta
        elif target_delta < 0.0:
            turnover = -cfg.turnover_penalty_out * (-target_delta)

        if drawdown > cfg.dd_threshold:
            self.drawdown_bars += 1
        else:
            self.drawdown_bars = 0
        drawdown_pen = -cfg.drawdown_penalty * max(0.0, drawdown - cfg.dd_threshold)
        if self.drawdown_bars > 0:
            drawdown_pen -= cfg.drawdown_duration_penalty

        pending = self._trade_reward_pending
        breakdown = RewardBreakdown(
            base=base,
            turnover=turnover,
            drawdown=drawdown_pen,
            tail=pending["tail"],
            mae=pending["mae"],
            time=pending["time"],
            ruin=-cfg.ruin_penalty if ruined else 0.0,
        )
        self._trade_reward_pending = {"mae": 0.0, "time": 0.0, "tail": 0.0}
        return breakdown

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
        self._reset_execution_book()
        self._reset_trade_book()
        self.returns = []
        self.gross_returns = []
        self.costs = []
        self.turnovers = []
        self.weights = []
        self.record_dates = []
        self.equities = []
        self.btc_returns = []
        self.drawdowns = []
        self.rewards = []
        self.reward_bases = []
        self.reward_turnovers = []
        self.reward_drawdowns = []
        self.reward_tails = []
        self.reward_maes = []
        self.reward_times = []
        self.reward_ruins = []
        self.peak_equity = self.initial_cash
        self.drawdown_bars = 0
        # Keep the closed-trade tail history across training resets: a 30-day
        # episode often closes fewer than 20 trades, which would make the CVaR
        # term unreachable.  A fresh env object still starts with an empty window.
        self._trade_reward_pending = {"mae": 0.0, "time": 0.0, "tail": 0.0}
        return self._obs(), {}

    def step(self, action):
        target = float(np.asarray(action, dtype=float).reshape(-1)[0])
        if not np.isfinite(target):
            raise ValueError("action contains NaN/inf")
        desired = float(np.clip(target, 0.0, 1.0))
        return self._step_orders(desired)

    def step_orders(self, orders: Sequence[Order]):
        """Advance one bar using explicit order tickets decided at close[t].

        Tickets are matched against bar ``t+1`` and follow the engine's book
        rules: buying limits are day orders, selling limits and stops persist,
        and a new ordinary/stop order overwrites the previous one in its slot.
        Pass no ticket to leave resting closing orders alone; call
        ``engine.cancel_exit()`` to cancel a pending closing market/limit order.
        Target-weight generation is skipped for this bar, so the path can
        express any buy/sell market/limit price.
        """
        tickets = list(orders)
        for order in tickets:
            if not isinstance(order, Order):
                raise TypeError("step_orders expects Order instances")
        self._steps_since_decision = self.decision_interval
        return self._step_orders(explicit_orders=tickets)


    def _step_orders(
        self,
        desired: float | None = None,
        *,
        explicit_orders: Sequence[Order] | None = None,
    ):
        """One bar with explicit orders: decide at close[t], fill at t+1."""
        start_equity = self.equity
        price_t = self.close[self.t]
        w_prev = self.weight
        target_delta = 0.0
        self._trade_reward_pending = {"mae": 0.0, "time": 0.0, "tail": 0.0}
        self._steps_since_decision += 1
        if explicit_orders is not None:
            # Submit into the two-slot book.  Resting sell limits/stops are
            # deliberately not cleared here: only a newer order in the same
            # slot (or a fill) removes them.
            for order in explicit_orders:
                self.engine.submit(order)
        elif self._steps_since_decision >= self.decision_interval:
            if desired is None:
                raise ValueError("desired target weight is required")
            self._steps_since_decision = 0
            if abs(desired - w_prev) < self.rebalance_threshold:
                target = w_prev
            else:
                target = w_prev + self.action_smoothing * (desired - w_prev)
            target_delta = target - w_prev
            self.engine.on_decision(
                target, price_t, self.equity, self.btc_qty, self.avg_entry, self.cash
            )

        fills = self.engine.on_bar(
            self.open[self.t + 1],
            self.high[self.t + 1],
            self.low[self.t + 1],
            self.close[self.t + 1],
            self.volume[self.t + 1],
            btc_qty=self.btc_qty,
            cash=self.cash,
        )
        fee_total = 0.0
        maker_total = 0.0
        taker_total = 0.0
        notional = 0.0
        for fill in fills:
            self._apply_fill(fill, self.t + 1)
            fee_total += fill.fee
            notional += fill.qty * fill.price
            if fill.maker:
                maker_total += fill.fee
            else:
                taker_total += fill.fee
        self._update_trade_excursion(self.low[self.t + 1], self.high[self.t + 1])
        if explicit_orders is None:
            self.engine.sync_stop(self.btc_qty, self.avg_entry)

        self.t += 1
        self.equity = self.cash + self.btc_qty * self.close[self.t]
        self.weight = (
            self.btc_qty * self.close[self.t] / self.equity if self.equity > 0.0 else 0.0
        )
        r_next = self.close[self.t] / self.close[self.t - 1] - 1.0
        net = self.equity / start_equity - 1.0 if start_equity > 0.0 else 0.0
        cost = fee_total / start_equity if start_equity > 0.0 else 0.0
        turnover = notional / start_equity if start_equity > 0.0 else 0.0
        gross = net + cost
        self.peak_equity = max(self.peak_equity, self.equity)
        peak = self.peak_equity
        drawdown = 1.0 - self.equity / peak if peak > 0.0 else 0.0
        ruined = bool(
            self.reward_config.ruin_threshold > 0.0
            and self.equity <= self.initial_cash * self.reward_config.ruin_threshold
        )
        breakdown = self._reward(
            net, drawdown, target_delta=target_delta, ruined=ruined
        )
        reward = breakdown.total
        unrealized = (
            self.btc_qty * (self.close[self.t] - self.avg_entry) if self.btc_qty > 0.0 else 0.0
        )

        self.returns.append(net)
        self.gross_returns.append(gross)
        self.costs.append(cost)
        self.turnovers.append(turnover)
        self.weights.append(self.weight)
        self.record_dates.append(self.dates[self.t])
        self.equities.append(self.equity)
        self.btc_returns.append(r_next)
        self.drawdowns.append(drawdown)
        self.rewards.append(reward)
        self.reward_bases.append(breakdown.base)
        self.reward_turnovers.append(breakdown.turnover)
        self.reward_drawdowns.append(breakdown.drawdown)
        self.reward_tails.append(breakdown.tail)
        self.reward_maes.append(breakdown.mae)
        self.reward_times.append(breakdown.time)
        self.reward_ruins.append(breakdown.ruin)
        self.cashs.append(self.cash)
        self.btc_qtys.append(self.btc_qty)
        self.avg_entries.append(self.avg_entry)
        self.realized_pnls.append(self.realized_pnl)
        self.unrealized_pnls.append(unrealized)
        self.fill_counts.append(len(fills))
        self.maker_fees.append(maker_total)
        self.taker_fees.append(taker_total)

        terminated = bool(self.t >= self.end_t or ruined)
        truncated = (
            not terminated
            and self.episode_length is not None
            and self.t - self.episode_t0 >= self.episode_length
        )
        info = {
            "date": _format_bar_date(self.dates[self.t]),
            "equity": self.equity,
            "weight": self.weight,
            "turnover": turnover,
            "cost": cost,
            "net_return": net,
            "gross_return": gross,
            "btc_return": r_next,
            "cash": self.cash,
            "btc_qty": self.btc_qty,
            "avg_entry": self.avg_entry,
            "fill_count": len(fills),
            "maker_fee_paid": maker_total,
            "taker_fee_paid": taker_total,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": unrealized,
            "pending_orders": len(self.engine.pending),
            "drawdown": drawdown,
            "reward": reward,
            **breakdown.as_dict(),
            "bankrupt": ruined,
            "trade_id": self._trade["trade_id"] if self._trade is not None else 0,
        }
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        return None

    # ------------------------------------------------------------- bookkeeping
    def history(self) -> pd.DataFrame:
        """Per-bar record of the last episode (dates are the return dates)."""
        # A still-open position is marked at the last close so the trade log is
        # complete; equity itself is unchanged by this reporting-only close.
        if self._trade is not None:
            self._close_trade(self.close[self.t], self.t, "episode_end", mark=True)
        data = {
            "date": self.record_dates,
            "equity": self.equities,
            "weight": self.weights,
            "bar_return": self.returns,
            "gross_return": self.gross_returns,
            "transaction_cost": self.costs,
            "turnover": self.turnovers,
            "btc_return": self.btc_returns,
            "drawdown": self.drawdowns,
            "reward": self.rewards,
            "reward_base": self.reward_bases,
            "reward_turnover": self.reward_turnovers,
            "reward_drawdown": self.reward_drawdowns,
            "reward_tail": self.reward_tails,
            "reward_mae": self.reward_maes,
            "reward_time": self.reward_times,
            "reward_ruin": self.reward_ruins,
        }
        data.update(
            {
                "cash": self.cashs,
                "btc_qty": self.btc_qtys,
                "avg_entry": self.avg_entries,
                "realized_pnl": self.realized_pnls,
                "unrealized_pnl": self.unrealized_pnls,
                "fill_count": self.fill_counts,
                "maker_fee_paid": self.maker_fees,
                "taker_fee_paid": self.taker_fees,
            }
        )
        return pd.DataFrame(data)

    def trade_log(self) -> pd.DataFrame:
        """One row per continuous long position, including open mark-to-market."""
        columns = [
            "trade_id",
            "status",
            "entry_date",
            "exit_date",
            "entry_price",
            "exit_price",
            "qty",
            "pnl",
            "return_pct",
            "fees",
            "bars_held",
            "mae",
            "mfe",
            "n_fills",
            "exit_reason",
        ]
        rows = list(self.trades)
        if self._trade is not None:
            saved = self._trade
            self._close_trade(self.close[self.t], self.t, "episode_end", mark=True)
            rows.append(self.trades.pop())
            self._trade = saved
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows, columns=columns)
