#!/usr/bin/env python
"""Train a PPO agent on BTC-USDT spot and backtest it out of sample.

Pipeline
  1. load (or optionally fetch) Binance BTCUSDT klines (15-minute by default, any
     bar size dividing 1440 minutes via --bar-minutes)
  2. build causal technical features and z-score them on the train window only
  3. train PPO on the train window with random fixed-length episodes
  4. walk the test window once, long-only with fees, and compare against
     buy-and-hold, cash, a moving-average trend rule and the public factor
     benchmarks
  5. write a self-contained run directory under results/<date>_<time>_seed<seed>/

Example
  D:/miniconda/envs/finrl/python.exe scripts/rl_btc_backtest.py \
      --train-start 2019-01-01 --train-end 2024-01-01 \
      --test-start 2024-01-01 \
      --timesteps 100000 --fee 0.001
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import (  # noqa: E402
    MINUTES_PER_DAY,
    POSITION_FEATURE_COLUMNS,
    BTCPositionEnv,
    FeatureScaler,
    FEATURE_COLUMNS,
    build_features,
    periods_per_year,
)
from execution import ExecutionConfig  # noqa: E402
from factors import FACTOR_NAMES, FACTOR_SPECS, factor_targets  # noqa: E402
from reward import RewardConfig  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "crypto" / "BTCUSDT_1d.csv"
# Binance interval labels for the bar sizes we can name; any other divisor of
# 1440 still works, it just needs an explicit --data file.
INTERVAL_LABELS = {
    1: "1m",
    5: "5m",
    15: "15m",
    30: "30m",
    60: "1h",
    240: "4h",
    1440: "1d",
}
DEFAULT_DATA_BY_BAR = {
    minutes: ROOT / "data" / "crypto" / f"BTCUSDT_{label}.csv"
    for minutes, label in INTERVAL_LABELS.items()
}

# Observation fed to the policy when --features is not given.  The compact set
# leaves out the calendar columns and the volume z-score; both stay available
# through --features.
COMPACT_DAILY_FEATURES = [
    "ret1",
    "ret5",
    "ret20",
    "vol20",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "dist_sma50",
    "dd30",
]
COMPACT_INTRADAY_FEATURES = [
    "ret1",
    "ret4",
    "ret16",
    "ret96",
    "vol96",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "dist_sma480",
    "dd96",
]


class _Tee:
    """Mirror stdout/stderr into the run log so each run is self-contained."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.streams[0].fileno()


def path_label(path: Path) -> str:
    """Repository-relative POSIX path when possible, absolute otherwise."""
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(Path(path).resolve())


def parse_seeds(value) -> list[int]:
    """Accept a comma-separated string or an already-parsed sequence."""
    if isinstance(value, (list, tuple)):
        seeds = [int(v) for v in value]
    else:
        seeds = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not seeds:
        raise SystemExit("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"duplicate seeds: {seeds}")
    return seeds


def make_run_id(args: argparse.Namespace) -> str:
    seeds = parse_seeds(getattr(args, "seeds", "42"))
    seed_tag = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}x{len(seeds)}"
    run_id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_seed{seed_tag}"
    if args.bar_minutes != 1440:
        run_id += f"_{args.bar_minutes}m"
    if args.action_smoothing != 1.0:
        run_id += "_smooth" + f"{args.action_smoothing:g}".replace(".", "p")
    return run_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--bar-minutes",
        type=int,
        default=15,
        help="bar size in minutes: 15 = 15-minute (default), 1440 = daily; any "
        "divisor of 1440 works, and crypto trades 24/7",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=None,
        help="OHLCV CSV (default: data/crypto/BTCUSDT_<interval>.csv when known)",
    )
    p.add_argument("--fetch", action="store_true", help="download the CSV first if it is missing")
    p.add_argument("--train-start", default="2019-01-01", help="first training bar (inclusive)")
    p.add_argument(
        "--train-end",
        default="2024-01-01",
        help="training end boundary (exclusive); a bare date means 00:00 that day",
    )
    p.add_argument("--test-start", default="2024-01-01", help="first test bar (inclusive)")
    p.add_argument(
        "--test-end",
        default="",
        help="test end boundary (exclusive; empty = last bar in the file)",
    )
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument(
        "--seeds",
        default="42",
        help="comma-separated random seeds; each seed trains a separate model and the "
        "run summary aggregates them (default: 42)",
    )
    p.add_argument(
        "--features",
        default=None,
        help="comma-separated feature columns to feed the policy; when given, exactly "
        "these market and/or dynamic position features are used; when omitted, the "
        "compact market default is used",
    )
    p.add_argument(
        "--window",
        type=int,
        default=32,
        help="observation window in bars (default: 32 for 15m); scale it to the bar size yourself",
    )
    p.add_argument(
        "--episode-length",
        type=int,
        default=2880,
        help="training episode length in bars (default: 2880, 30 days of 15m bars); "
        "evaluation runs the full test window",
    )
    p.add_argument(
        "--ma-lookback",
        type=int,
        default=1920,
        help="MA-trend benchmark lookback in bars (default: 1920, 20 days of 15m bars)",
    )
    p.add_argument("--fee", type=float, default=0.001, help="per-leg fee on traded notional (0.001 = 10 bps)")
    p.add_argument(
        "--maker-fee",
        type=float,
        default=None,
        help="maker fee for resting limit fills (default: --fee)",
    )
    p.add_argument(
        "--taker-fee",
        type=float,
        default=None,
        help="taker fee for market/stop fills (default: --fee)",
    )
    p.add_argument(
        "--entry-order-type",
        choices=("limit", "market"),
        default="limit",
        help="entry: limit below the decision close (default) or next-open market",
    )
    p.add_argument(
        "--exit-order-type",
        choices=("limit", "market"),
        default="market",
        help="reduction/exit: next-open market (default) or limit above the decision close",
    )
    p.add_argument(
        "--limit-offset-bps",
        type=float,
        default=10.0,
        help="generated limit offset from the decision close (below for buys, above for sells)",
    )
    p.add_argument("--slippage-bps", type=float, default=0.0, help="adverse slippage on market/stop fills")
    p.add_argument("--stop-loss-pct", type=float, default=0.0, help="protective stop below average entry; 0 disables")
    p.add_argument("--fill-buffer-bps", type=float, default=0.0, help="extra limit-trigger buffer")
    p.add_argument(
        "--order-refresh-threshold",
        type=float,
        default=0.02,
        help="re-place a resting entry only when the target moves more than this",
    )
    p.add_argument("--initial-cash", type=float, default=100_000.0)
    p.add_argument("--reward-scaling", type=float, default=10.0, help="scale applied to log1p(net return)")
    p.add_argument("--reward-turnover-in", type=float, default=0.02, help="penalty per unit of rising target weight")
    p.add_argument("--reward-turnover-out", type=float, default=0.005, help="penalty per unit of falling target weight (cheaper exits)")
    p.add_argument("--reward-drawdown-penalty", type=float, default=0.0, help="penalty per unit of drawdown above the threshold")
    p.add_argument("--reward-drawdown-duration-penalty", type=float, default=0.0, help="penalty per bar spent above the drawdown threshold")
    p.add_argument("--reward-dd-threshold", type=float, default=0.2, help="drawdown level at which drawdown penalties start")
    p.add_argument("--reward-tail-penalty", type=float, default=0.0, help="trade-close CVaR penalty per shortfall below the trade-return quantile")
    p.add_argument("--reward-tail-quantile", type=float, default=0.05, help="quantile of prior closed-trade returns used by the tail penalty")
    p.add_argument("--reward-tail-window", type=int, default=200, help="closed trades kept for the trade-return tail quantile")
    p.add_argument("--reward-mae-penalty", type=float, default=0.0, help="trade-close penalty per unit of adverse excursion")
    p.add_argument("--reward-time-penalty", type=float, default=0.0, help="trade-close penalty per target_bars of excess holding time")
    p.add_argument("--reward-target-bars", type=int, default=0, help="holding-time target used by --reward-time-penalty")
    p.add_argument("--reward-ruin-penalty", type=float, default=5.0, help="terminal penalty when equity falls below the ruin threshold")
    p.add_argument("--reward-ruin-threshold", type=float, default=0.1, help="ruin when equity <= this fraction of initial cash (0 disables)")
    p.add_argument("--reward-net-floor", type=float, default=-0.999, help="lower clip applied to net returns before log1p")
    p.add_argument("--reward-net-ceiling", type=float, default=1.0, help="upper clip applied to net returns before log1p")
    p.add_argument("--bootstrap", type=int, default=200, help="block-bootstrap resamples (0 disables)")
    p.add_argument("--bootstrap-block", type=int, default=0, help="block length in bars (0 = n^(1/3))")
    p.add_argument("--no-stress", dest="stress", action="store_false", help="skip fee/delay/slippage stress tests")
    p.set_defaults(stress=True)
    p.add_argument(
        "--execution-delay-bars",
        type=int,
        default=0,
        help="baseline action delay in bars applied only during evaluation (default: 0)",
    )
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--gamma", type=float, default=0.998, help="discount factor (default: 0.998)")
    p.add_argument("--net-arch", default="128,128")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads (0 = leave default)")
    p.add_argument(
        "--action-smoothing",
        type=float,
        default=1.0,
        help="fraction of the way to the requested weight moved per bar (default: 1.0; "
        "1.0 trades straight to the requested weight)",
    )
    p.add_argument(
        "--decision-interval",
        type=int,
        default=1,
        help="bars between rebalances (default: 1 = every bar)",
    )
    p.add_argument(
        "--rebalance-threshold",
        type=float,
        default=0.0,
        help="no-trade band on weight deviation (default: 0.0 = always trade)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="run directory (default: results/<YYYY-MM-DD_HHMMSS>_seed<seed>[_smooth<alpha>])",
    )
    return p.parse_args()


def build_execution_config(
    args: argparse.Namespace, *, overrides: dict | None = None
) -> ExecutionConfig:
    """Build the order-execution config shared by training and evaluation."""
    fee = float(getattr(args, "fee", 0.001))
    maker_fee = getattr(args, "maker_fee", None)
    taker_fee = getattr(args, "taker_fee", None)
    config = ExecutionConfig(
        maker_fee=fee if maker_fee is None else maker_fee,
        taker_fee=fee if taker_fee is None else taker_fee,
        entry_order_type=getattr(args, "entry_order_type", "limit"),
        exit_order_type=getattr(args, "exit_order_type", "market"),
        slippage_bps=getattr(args, "slippage_bps", 0.0),
        limit_offset_bps=getattr(args, "limit_offset_bps", 10.0),
        stop_loss_pct=getattr(args, "stop_loss_pct", 0.0),
        fill_buffer_bps=getattr(args, "fill_buffer_bps", 0.0),
        order_refresh_threshold=getattr(args, "order_refresh_threshold", 0.02),
    )
    return replace(config, **overrides) if overrides else config


def build_reward_config(args: argparse.Namespace) -> RewardConfig:
    """Build the cost-aware reward config from CLI arguments."""
    return RewardConfig(
        scaling=getattr(args, "reward_scaling", 10.0),
        turnover_penalty_in=getattr(args, "reward_turnover_in", 0.02),
        turnover_penalty_out=getattr(args, "reward_turnover_out", 0.005),
        drawdown_penalty=getattr(args, "reward_drawdown_penalty", 0.0),
        drawdown_duration_penalty=getattr(
            args, "reward_drawdown_duration_penalty", 0.0
        ),
        dd_threshold=getattr(args, "reward_dd_threshold", 0.2),
        tail_penalty=getattr(args, "reward_tail_penalty", 0.0),
        tail_quantile=getattr(args, "reward_tail_quantile", 0.05),
        tail_window=getattr(args, "reward_tail_window", 200),
        mae_penalty=getattr(args, "reward_mae_penalty", 0.0),
        time_penalty=getattr(args, "reward_time_penalty", 0.0),
        target_bars=getattr(args, "reward_target_bars", 0),
        ruin_penalty=getattr(args, "reward_ruin_penalty", 5.0),
        ruin_threshold=getattr(args, "reward_ruin_threshold", 0.1),
        net_floor=getattr(args, "reward_net_floor", -0.999),
        net_ceiling=getattr(args, "reward_net_ceiling", 1.0),
    )


def resolve_timeframe(args: argparse.Namespace) -> tuple[Path, int, int]:
    """Validate the bar size, pick the default CSV, and return (path, bars/year, bars/day).

    Every time-scale argument is a plain bar count supplied by the caller; this function
    deliberately does not derive or rescale them from --bar-minutes.
    """
    bar_minutes = int(args.bar_minutes)
    if bar_minutes <= 0 or MINUTES_PER_DAY % bar_minutes != 0:
        raise SystemExit(
            f"--bar-minutes must be a positive divisor of {MINUTES_PER_DAY}, "
            f"got {bar_minutes}"
        )
    ppy = periods_per_year(bar_minutes)
    bars_per_day = MINUTES_PER_DAY // bar_minutes

    if args.window < 1:
        raise SystemExit(f"window must be >= 1, got {args.window}")
    if args.episode_length < 1:
        raise SystemExit(f"episode_length must be >= 1, got {args.episode_length}")
    if args.decision_interval < 1:
        raise SystemExit(f"decision_interval must be >= 1, got {args.decision_interval}")
    if not 0.0 < args.action_smoothing <= 1.0:
        raise SystemExit(f"action_smoothing must be in (0, 1], got {args.action_smoothing}")
    if not 0.0 <= args.rebalance_threshold < 1.0:
        raise SystemExit(f"rebalance_threshold must be in [0, 1), got {args.rebalance_threshold}")
    if args.ma_lookback < 1:
        raise SystemExit(f"ma_lookback must be >= 1, got {args.ma_lookback}")
    if not 0.0 < args.gamma < 1.0:
        raise SystemExit(f"gamma must be in (0, 1), got {args.gamma}")
    try:
        build_execution_config(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        build_reward_config(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if hasattr(args, "seeds"):
        args.seeds = parse_seeds(args.seeds)
    if getattr(args, "bootstrap", 0) < 0:
        raise SystemExit("--bootstrap must be >= 0")
    if getattr(args, "bootstrap_block", 0) < 0:
        raise SystemExit("--bootstrap-block must be >= 0")
    if getattr(args, "execution_delay_bars", 0) < 0:
        raise SystemExit("--execution-delay-bars must be >= 0")

    if args.data is None:
        data_path = DEFAULT_DATA_BY_BAR.get(bar_minutes)
        if data_path is None:
            raise SystemExit(
                f"no default CSV for --bar-minutes {bar_minutes}; pass --data "
                f"(named intervals: {sorted(DEFAULT_DATA_BY_BAR)})"
            )
    else:
        data_path = args.data if args.data.is_absolute() else ROOT / args.data
    return Path(data_path), ppy, bars_per_day


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prices(path: Path, fetch: bool, bar_minutes: int = 1440) -> pd.DataFrame:
    if not path.exists() and fetch:
        from fetch_btc_usdt import fetch_klines

        interval = INTERVAL_LABELS.get(int(bar_minutes))
        if interval is None:
            raise SystemExit(f"cannot auto-fetch --bar-minutes {bar_minutes}; pass --data")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = fetch_klines(
            "BTCUSDT", "2017-08-17", pd.Timestamp.utcnow().strftime("%Y-%m-%d"), interval, 30.0, 4
        )
        frame.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    if not path.exists():
        raise SystemExit(f"missing data file: {path} (run scripts/fetch_btc_usdt.py or pass --fetch)")
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if frame["date"].duplicated().any():
        raise SystemExit(f"{path} has duplicate dates")
    if (frame["close"] <= 0).any():
        raise SystemExit(f"{path} has non-positive close prices")
    return frame


def validate_windows(train_start: str, train_end: str, test_start: str, test_end: str | None) -> None:
    """Validate a half-open split: every window is [start, end), end=None means open."""
    tr_start, tr_end = pd.Timestamp(train_start), pd.Timestamp(train_end)
    te_start = pd.Timestamp(test_start)
    if tr_start >= tr_end:
        raise SystemExit(f"train_start must be before train_end: {train_start} >= {train_end}")
    if not test_end:
        if te_start < tr_end:
            raise SystemExit(f"train/test overlap: test_start={test_start} < train_end={train_end}")
        return
    te_end = pd.Timestamp(test_end)
    if te_start >= te_end:
        raise SystemExit(f"test_start must be before test_end: {test_start} >= {test_end}")
    if te_start < tr_end and tr_start < te_end:
        raise SystemExit(f"train/test overlap: [{train_start}, {train_end}) and [{test_start}, {test_end})")


def select_window(frame: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    """Rows with start <= date < end; end=None keeps everything from start on."""
    mask = frame["date"] >= pd.Timestamp(start)
    if end:
        mask = mask & (frame["date"] < pd.Timestamp(end))
    return frame.loc[mask]


def metrics_from_returns(returns: pd.Series, periods_per_year: int = 365) -> dict:
    """Standard performance metrics for a per-bar net-return series."""
    returns = pd.Series(returns).dropna().astype(float)
    if returns.empty:
        raise ValueError("empty return series")
    growth = float((1.0 + returns).prod())
    total = growth - 1.0
    years = max(len(returns) / periods_per_year, 1e-9)
    cagr = float(growth ** (1.0 / years) - 1.0) if growth > 0 else -1.0
    std = float(returns.std(ddof=1))
    vol = std * np.sqrt(periods_per_year)
    sharpe = float(returns.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    downside = returns[returns < 0].std(ddof=1)
    sortino = (
        float(returns.mean() / downside * np.sqrt(periods_per_year))
        if downside and downside > 0
        else 0.0
    )
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    return {
        "total_return": total,
        "cagr": cagr,
        "annual_volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": float((returns > 0).mean()),
        "days": int(len(returns)),
    }


def trade_metrics(trades: pd.DataFrame) -> dict:
    """Summarise round-trip trades (an open position is marked at the last close)."""
    empty = {
        "trades": 0,
        "win_rate": 0.0,
        "avg_return": 0.0,
        "median_return": 0.0,
        "avg_pnl": 0.0,
        "profit_factor": None,
        "expectancy": 0.0,
        "avg_bars_held": 0.0,
        "avg_mae": 0.0,
        "avg_mfe": 0.0,
        "avg_fees": 0.0,
        "best_trade": 0.0,
        "worst_trade": 0.0,
        "open_trades": 0,
    }
    if trades is None or trades.empty:
        return empty
    pnl = trades["pnl"].astype(float)
    ret = trades["return_pct"].astype(float)
    wins = pnl[pnl > 0.0]
    losses = pnl[pnl < 0.0]
    gross_profit = float(wins.sum())
    gross_loss = float(losses.sum())
    return {
        "trades": int(len(trades)),
        "win_rate": float((pnl > 0.0).mean()),
        "avg_return": float(ret.mean()),
        "median_return": float(ret.median()),
        "avg_pnl": float(pnl.mean()),
        "profit_factor": gross_profit / abs(gross_loss) if gross_loss < 0.0 else None,
        "expectancy": float(ret.mean()),
        "avg_bars_held": float(trades["bars_held"].mean()),
        "avg_mae": float(trades["mae"].mean()),
        "avg_mfe": float(trades["mfe"].mean()),
        "avg_fees": float(trades["fees"].mean()),
        "best_trade": float(ret.max()),
        "worst_trade": float(ret.min()),
        "open_trades": int((trades["status"] == "open").sum()),
    }


def _bootstrap_metric_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
    }


def block_bootstrap(
    returns: pd.Series,
    periods_per_year: int = 365,
    n_boot: int = 200,
    block_size: int = 0,
    seed: int = 42,
) -> dict | None:
    """Circular block bootstrap for total return, Sharpe and max drawdown.

    Overlapping blocks preserve local autocorrelation; the default block length
    is n^(1/3), which keeps the resample cheap on 100k-bar test windows.
    """
    values = np.asarray(pd.Series(returns).dropna(), dtype=float)
    n = len(values)
    if n_boot <= 0 or n < 8:
        return None
    if block_size <= 0:
        block_size = max(2, int(round(n ** (1.0 / 3.0))))
    block_size = min(int(block_size), n)
    n_blocks = int(np.ceil(n / block_size))
    offsets = np.arange(block_size)
    rng = np.random.default_rng(seed)

    totals, sharpes, drawdowns, cvars = [], [], [], []
    for _ in range(int(n_boot)):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]) % n
        sample = values[idx.ravel()[:n]]
        growth = float(np.prod(1.0 + sample))
        totals.append(growth - 1.0)
        std = float(sample.std(ddof=1))
        sharpes.append(float(sample.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0)
        equity = np.cumprod(1.0 + sample)
        drawdowns.append(float((equity / np.maximum.accumulate(equity) - 1.0).min()))
        tail = np.quantile(sample, 0.05)
        cvars.append(float(sample[sample <= tail].mean()) if np.any(sample <= tail) else 0.0)
    return {
        "n_boot": int(n_boot),
        "block_size": int(block_size),
        "total_return": _bootstrap_metric_summary(np.asarray(totals)),
        "sharpe": _bootstrap_metric_summary(np.asarray(sharpes)),
        "max_drawdown": _bootstrap_metric_summary(np.asarray(drawdowns)),
        "cvar_5": _bootstrap_metric_summary(np.asarray(cvars)),
    }


def align_benchmark_targets(
    signal: np.ndarray, test_len: int, eval_start: int, n_eval: int
) -> np.ndarray:
    """Align a causal signal on the full context with the evaluated test bars.

    The environment's first tradable bar is test[window - 1], so the signal at
    that close must drive the first simulated return.  Keep every test row
    before dropping the observation window; dropping one row here would leak
    the next bar's signal into the current return.
    """
    values = np.asarray(signal, dtype=float)
    if test_len <= 0:
        raise ValueError("test_len must be positive")
    if len(values) < test_len:
        raise ValueError("signal must cover all test rows")
    return values[-int(test_len) :][eval_start:][:n_eval]


def simulate_target_weights(prices: np.ndarray, targets: np.ndarray, fee: float) -> dict:
    """Replay a target-weight path through the same fee model as the env."""
    if len(prices) != len(targets) + 1:
        raise ValueError("prices must have one more element than targets")
    equity = 1.0
    weight = 0.0
    returns, costs, turnovers = [], [], []
    for i, target in enumerate(targets):
        r = prices[i + 1] / prices[i] - 1.0
        drift = weight * (1.0 + r) / (1.0 + weight * r) if 1.0 + weight * r > 0 else weight
        turnover = abs(float(target) - drift)
        cost = fee * turnover
        net = float(target) * r - cost
        equity *= 1.0 + net
        returns.append(net)
        costs.append(cost)
        turnovers.append(turnover)
        weight = float(target)
    return {
        "returns": np.asarray(returns),
        "costs": np.asarray(costs),
        "turnovers": np.asarray(turnovers),
        "equity": np.asarray([equity]),
    }


def buy_and_hold_returns(prices: np.ndarray, fee: float) -> np.ndarray:
    """Buy once at the first close (pay one fee), then hold to the end."""
    returns = prices[1:] / prices[:-1] - 1.0
    returns = returns.copy()
    returns[0] = (1.0 - fee) * (1.0 + returns[0]) - 1.0
    return returns


def ma_trend_targets(prices: np.ndarray, lookback: int = 200) -> np.ndarray:
    """Long when close > SMA(lookback), cash otherwise; signal known at t."""
    series = pd.Series(prices)
    sma = series.rolling(lookback, min_periods=lookback).mean()
    return (series > sma).astype(float).to_numpy()[:-1]


def train_ppo(args, train: pd.DataFrame, feature_cols: list[str], seed: int):
    import torch
    from stable_baselines3.common.monitor import Monitor

    from ppo_model import PPOModel

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    env = BTCPositionEnv(
        train,
        window=args.window,
        fee=args.fee,
        initial_cash=args.initial_cash,
        random_start=True,
        episode_length=args.episode_length,
        action_smoothing=args.action_smoothing,
        rebalance_threshold=args.rebalance_threshold,
        decision_interval=args.decision_interval,
        feature_cols=feature_cols,
        execution_config=build_execution_config(args),
        reward_config=build_reward_config(args),
    )
    env = Monitor(env)
    arch = [int(x) for x in args.net_arch.split(",") if x.strip()]
    model = PPOModel(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": arch},
        seed=seed,
        device="cpu",
        verbose=1,
        tensorboard_log=None,
    )
    started = time.time()
    model.learn(total_timesteps=args.timesteps)
    elapsed = time.time() - started
    print(f"[train] PPO {args.timesteps} steps in {elapsed:.1f}s ({args.timesteps / elapsed:.0f} steps/s)")
    return model, elapsed


def evaluate_policy(
    model,
    test: pd.DataFrame,
    args,
    feature_cols: list[str],
    execution_config: ExecutionConfig | None = None,
    action_delay: int = 0,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    env = BTCPositionEnv(
        test,
        window=args.window,
        fee=args.fee,
        initial_cash=args.initial_cash,
        random_start=False,
        episode_length=None,
        action_smoothing=args.action_smoothing,
        rebalance_threshold=args.rebalance_threshold,
        decision_interval=args.decision_interval,
        feature_cols=feature_cols,
        execution_config=execution_config or build_execution_config(args),
        reward_config=build_reward_config(args),
    )
    obs, _ = env.reset()
    done = False
    queued: deque[np.ndarray] = deque()
    delay = max(int(action_delay), 0)
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        queued.append(np.asarray(action, dtype=np.float32))
        if delay > 0 and len(queued) <= delay:
            executed = np.array([0.0], dtype=np.float32)
        else:
            executed = queued.popleft()
        obs, _reward, terminated, truncated, _info = env.step(executed)
        done = terminated or truncated
    history = env.history()
    # First recorded return is the bar after the observation warm-up.
    first_bar = env.start_t + 1
    history["btc_close"] = env.close[first_bar : first_bar + len(history)]
    history["equity"] = env.equities
    return history, {"avg_exposure": float(history["weight"].mean())}, env.trade_log()


def _summary_header(summary: dict) -> list[str]:
    cfg = summary["config"]
    return [
        f"- generated: {summary['generated_at']}",
        f"- data: {summary['data']['path']} ({summary['data']['first_date']} .. {summary['data']['last_date']})",
        f"- train: {summary['windows']['train']}",
        f"- test: {summary['windows']['test']} (out of sample)",
        f"- seeds: {cfg.get('seeds', [cfg.get('seed')])} (this run: {cfg.get('seed')})",
        f"- bar size: {cfg['bar_minutes']} minutes ({cfg['bars_per_year']} bars/year, 24/7)",
        f"- fee: {cfg['fee']:.4%} per leg, long-only spot, no leverage",
        (
            f"- execution: entry {cfg['execution']['entry_order_type']}, "
            f"exit {cfg['execution']['exit_order_type']}, "
            f"maker {cfg['execution']['maker_fee']:.4%}, taker {cfg['execution']['taker_fee']:.4%}, "
            f"limit offset {cfg['execution']['limit_offset_bps']:g} bps, "
            f"stop {cfg['execution']['stop_loss_pct']:.2%}"
        ),
        f"- execution delay: {cfg.get('execution_delay_bars', 0)} bar(s)",
        f"- reward: {cfg['reward']['mode']} (scaling {cfg['reward']['scaling']:g}, "
        f"net [{cfg['reward']['net_floor']:g}, {cfg['reward']['net_ceiling']:g}])",
        f"- reward terms: turnover in/out {cfg['reward']['turnover_penalty_in']:g}/"
        f"{cfg['reward']['turnover_penalty_out']:g}, dd {cfg['reward']['drawdown_penalty']:g} "
        f"above {cfg['reward']['dd_threshold']:.2%} (+duration "
        f"{cfg['reward']['drawdown_duration_penalty']:g}), tail "
        f"{cfg['reward']['tail_penalty']:g} over {cfg['reward']['tail_window']} trades, "
        f"mae {cfg['reward']['mae_penalty']:g}, time {cfg['reward']['time_penalty']:g}/"
        f"{cfg['reward']['target_bars']} bars, ruin {cfg['reward']['ruin_penalty']:g} "
        f"at {cfg['reward']['ruin_threshold']:.2%}",
        f"- window: {cfg['window']} bars; episode length: {cfg['episode_length']} bars",
        f"- rebalance: every {cfg['decision_interval']} bar(s), no-trade band "
        f"{cfg['rebalance_threshold']:.2%}, action smoothing {cfg['action_smoothing']:g}",
        f"- gamma: {cfg['gamma']:g}; MA-trend lookback: {cfg['ma_lookback']} bars",
        f"- factor benchmarks: {', '.join(cfg.get('factor_benchmarks', {})) or 'none'}",
    ]


def _metrics_table(summary: dict) -> list[str]:
    lines = [
        "| strategy | total return | CAGR | Sharpe | Sortino | max DD | Calmar | win rate | "
        "exposure | cost/yr | turnover/yr |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary["results"].items():
        lines.append(
            "| {name} | {total:.2%} | {cagr:.2%} | {sharpe:.2f} | {sortino:.2f} | {dd:.2%} | "
            "{calmar:.2f} | {win:.2%} | {exposure:.2f} | {cost:.2%} | {turnover:.1f}x |".format(
                name=name,
                total=row["total_return"],
                cagr=row["cagr"],
                sharpe=row["sharpe"],
                sortino=row["sortino"],
                dd=row["max_drawdown"],
                calmar=row["calmar"],
                win=row["win_rate"],
                exposure=row.get("avg_exposure", 1.0 if name == "buy_and_hold" else 0.0),
                cost=row.get("annual_cost_drag", 0.0),
                turnover=row.get("turnover_per_year", 0.0),
            )
        )
    return lines


def _factor_table(summary: dict) -> list[str]:
    specs = summary.get("config", {}).get("factor_benchmarks") or FACTOR_SPECS
    lines = [
        "",
        "## Public factor benchmarks",
        "",
        "Long-only, causal weights decided on close[t] and charged the same per-leg fee; "
        "each factor is a horizontal baseline, not a discovered signal.",
        "",
        "| strategy | definition | total return | Sharpe | max DD | turnover/yr | cost/yr |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, description in specs.items():
        row = summary["results"].get(f"factor_{name}")
        if row is None:
            continue
        lines.append(
            f"| factor_{name} | {description} | {row['total_return']:+.2%} | "
            f"{row['sharpe']:.2f} | {row['max_drawdown']:.2%} | "
            f"{row.get('turnover_per_year', 0.0):.1f}x | "
            f"{row.get('annual_cost_drag', 0.0):.2%} |"
        )
    return lines


def write_metrics(summary: dict, path: Path) -> None:
    lines = ["# BTC-USDT spot RL backtest — metrics", ""]
    lines += _summary_header(summary)
    lines += [""] + _metrics_table(summary)
    lines += [
        "",
        "Notes: all strategies start at 1.0 on the first test bar and pay the same per-leg fee.",
        "Buy-and-hold pays one entry fee; the RL, MA and factor rules pay on every rebalance.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")






def _trade_table(summary: dict) -> list[str]:
    trades = summary.get("trades") or {}
    if not trades.get("trades"):
        return ["", "No completed trades."]
    pf = trades.get("profit_factor")
    pf_text = "n/a" if pf is None else f"{pf:.2f}"
    return [
        "",
        "## Trades",
        "",
        "| trades | win rate | avg return | median | profit factor | avg bars | avg MAE | avg MFE | open |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| {n} | {win:.2%} | {avg:+.2%} | {med:+.2%} | {pf} | {bars:.1f} | {mae:.2%} | {mfe:.2%} | {open} |".format(
            n=trades["trades"],
            win=trades["win_rate"],
            avg=trades["avg_return"],
            med=trades["median_return"],
            pf=pf_text,
            bars=trades["avg_bars_held"],
            mae=trades["avg_mae"],
            mfe=trades["avg_mfe"],
            open=trades["open_trades"],
        ),
        "",
        "MAE/MFE use the holding bar's low/high against the average entry price.",
    ]


def _stress_table(summary: dict) -> list[str]:
    stress = summary.get("stress") or {}
    if not stress:
        return []
    lines = [
        "",
        "## Stress tests",
        "",
        "| scenario | total return | Sharpe | max drawdown |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in stress.items():
        lines.append(
            f"| {name} | {row['total_return']:+.2%} | {row['sharpe']:.2f} | {row['max_drawdown']:.2%} |"
        )
    return lines


def _bootstrap_table(summary: dict) -> list[str]:
    bootstrap = summary.get("bootstrap") or {}
    first = next((row for row in bootstrap.values() if row), None)
    if first is None:
        return []
    lines = [
        "",
        f"## Block bootstrap ({first['n_boot']} resamples, "
        f"block {first['block_size']} bars, 95% interval)",
        "",
        "| strategy | total return | Sharpe | max drawdown |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in bootstrap.items():
        if row is None:
            continue
        total = row["total_return"]
        sharpe = row["sharpe"]
        drawdown = row["max_drawdown"]
        lines.append(
            f"| {name} | {total['mean']:+.2%} [{total['low']:+.2%}, {total['high']:+.2%}] | "
            f"{sharpe['mean']:.2f} [{sharpe['low']:.2f}, {sharpe['high']:.2f}] | "
            f"{drawdown['mean']:.2%} [{drawdown['low']:.2%}, {drawdown['high']:.2%}] |"
        )
    return lines


def write_report(summary: dict, path: Path) -> None:
    rl = summary["results"]["rl_ppo"]
    bh = summary["results"]["buy_and_hold"]
    ma = summary["results"]["ma_trend"]
    factor_rows = {
        name: row for name, row in summary["results"].items() if name.startswith("factor_")
    }
    factor_conclusion: list[str] = []
    if factor_rows:
        best_factor, best_row = max(factor_rows.items(), key=lambda item: item[1]["sharpe"])
        factor_conclusion = [
            f"- Best public factor by Sharpe: {best_factor} total {best_row['total_return']:+.2%}, "
            f"Sharpe {best_row['sharpe']:.2f}, max drawdown {best_row['max_drawdown']:.2%}; "
            f"PPO minus best factor: {100.0 * (rl['total_return'] - best_row['total_return']):+.2f} pp.",
        ]
    lines = [
        f"# BTC-USDT spot RL backtest — {summary['run_id']} (seed {summary['config']['seed']})",
        "",
    ]
    lines += _summary_header(summary)
    lines += ["", "## Results", ""]
    lines += _metrics_table(summary)
    lines += _factor_table(summary)
    lines += _trade_table(summary)
    lines += _stress_table(summary)
    lines += _bootstrap_table(summary)
    lines += [
        "",
        "## Conclusions",
        "",
        "- PPO returned {rl:+.2%} vs buy-and-hold {bh:+.2%} ({d_bh:+.2f} pp); "
        "Sharpe {rs:.2f} vs {bs:.2f}; max drawdown {rd:.2%} vs {bd:.2%}.".format(
            rl=rl["total_return"],
            bh=bh["total_return"],
            d_bh=100.0 * (rl["total_return"] - bh["total_return"]),
            rs=rl["sharpe"],
            bs=bh["sharpe"],
            rd=rl["max_drawdown"],
            bd=bh["max_drawdown"],
        ),
        "- Against the MA-trend rule ({lb} bars): PPO {rl:+.2%} vs {ma:+.2%} ({d_ma:+.2f} pp), "
        "Sharpe {rs:.2f} vs {ms:.2f}, max drawdown {rd:.2%} vs {md:.2%}.".format(
            lb=summary["config"]["ma_lookback"],
            rl=rl["total_return"],
            ma=ma["total_return"],
            d_ma=100.0 * (rl["total_return"] - ma["total_return"]),
            rs=rl["sharpe"],
            ms=ma["sharpe"],
            rd=rl["max_drawdown"],
            md=ma["max_drawdown"],
        ),
        *factor_conclusion,
        "- Average turnover per bar {to:.2%}; annual fee drag {cost:.2%}. "
        "Treat the fee assumption as a first-order input.".format(
            to=rl.get("avg_turnover_per_bar", 0.0),
            cost=rl.get("annual_cost_drag", 0.0),
        ),
        "",
        "## Caveats",
        "",
        "- Single chronological split; the bootstrap describes sampling noise, not regime robustness.",
        "- Orders decided at bar close and filled on the next bar; no spread or market impact.",
        "- Stress tests are re-evaluations of the same trained policy, not retraining.",
        "- Multi-seed dispersion is reported at the parent run directory; one seed is not evidence.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_seed(
    args: argparse.Namespace,
    seed: int,
    out_dir: Path,
    raw: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    scaler: FeatureScaler,
    data_path: Path,
    periods_per_year_value: int,
    feature_cols: list[str],
) -> dict:
    """Train, evaluate, stress-test and write one seed's run directory."""
    set_seed(seed)
    for sub in ("model", "data", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    print(f"\n[seed {seed}] out_dir={out_dir}")

    model, train_seconds = train_ppo(args, train, feature_cols, seed)
    model_path = out_dir / "model" / "ppo_btcusdt.zip"
    model.save(model_path)
    scaler_path = out_dir / "model" / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")

    history, eval_info, trades = evaluate_policy(
        model, test, args, feature_cols, action_delay=args.execution_delay_bars
    )
    rl_returns = history["bar_return"].astype(float)
    years = max(len(history) / periods_per_year_value, 1e-9)
    rl_metrics = metrics_from_returns(rl_returns, periods_per_year=periods_per_year_value)
    rl_metrics["avg_exposure"] = eval_info["avg_exposure"]
    rl_metrics["avg_turnover_per_bar"] = float(history["turnover"].mean())
    rl_metrics["turnover_per_year"] = float(history["turnover"].sum() / years)
    rl_metrics["gross_total_return"] = float(np.prod(1.0 + history["gross_return"].to_numpy()) - 1.0)
    rl_metrics["annual_cost_drag"] = float(history["transaction_cost"].mean() * periods_per_year_value)
    rl_metrics["total_cost"] = float(history["transaction_cost"].sum())

    trade_summary = trade_metrics(trades)
    for key, value in trade_summary.items():
        rl_metrics[f"trade_{key}"] = value

    # The env's first observation needs window bars, so its first tradable bar
    # is test[window-1].  Align every benchmark to that same start.
    full_prices = test["close"].to_numpy(dtype=float)
    eval_start = args.window - 1
    prices = full_prices[eval_start:]
    # Ruin can terminate the RL episode before the end of the test window.  In
    # that case compare against benchmarks over the same realised bars, not the
    # full test set.
    n_eval = len(history)
    bh_returns = buy_and_hold_returns(prices, args.fee)[:n_eval]
    bh_metrics = metrics_from_returns(pd.Series(bh_returns), periods_per_year=periods_per_year_value)
    bh_metrics["avg_exposure"] = 1.0
    bh_metrics["turnover_per_year"] = 1.0 / years

    # Warm the moving average on pre-test history so the MA rule is not stuck
    # in cash for its first lookback bars.
    context = raw if args.test_end is None or args.test_end == "" else raw.loc[raw["date"] < pd.Timestamp(args.test_end)]
    context_prices = context["close"].to_numpy(dtype=float)
    ma_all = ma_trend_targets(context_prices, lookback=args.ma_lookback)
    ma_targets = align_benchmark_targets(ma_all, len(test), eval_start, n_eval)
    ma_sim = simulate_target_weights(prices[: n_eval + 1], ma_targets, args.fee)
    ma_metrics = metrics_from_returns(pd.Series(ma_sim["returns"]), periods_per_year=periods_per_year_value)
    ma_metrics["avg_exposure"] = float(ma_targets.mean())
    ma_metrics["avg_turnover_per_bar"] = float(ma_sim["turnovers"].mean())
    ma_metrics["turnover_per_year"] = float(ma_sim["turnovers"].sum() / years)
    ma_metrics["gross_total_return"] = float(
        np.prod(1.0 + ma_sim["returns"] + ma_sim["costs"]) - 1.0
    )
    ma_metrics["annual_cost_drag"] = float(ma_sim["costs"].mean() * periods_per_year_value)

    cash_returns = np.zeros(len(history), dtype=float)
    cash_metrics = metrics_from_returns(pd.Series(cash_returns), periods_per_year=periods_per_year_value)
    cash_metrics["turnover_per_year"] = 0.0

    results = {
        "rl_ppo": rl_metrics,
        "buy_and_hold": bh_metrics,
        "ma_trend": ma_metrics,
    }
    factor_curves: dict[str, np.ndarray] = {}
    factor_returns: dict[str, np.ndarray] = {}
    for factor_name in FACTOR_NAMES:
        factor_all = factor_targets(
            factor_name, context, bar_minutes=args.bar_minutes
        ).to_numpy(dtype=float)
        factor_weights = align_benchmark_targets(factor_all, len(test), eval_start, n_eval)
        factor_sim = simulate_target_weights(
            prices[: n_eval + 1], factor_weights, args.fee
        )
        factor_metrics = metrics_from_returns(
            pd.Series(factor_sim["returns"]), periods_per_year=periods_per_year_value
        )
        factor_metrics["avg_exposure"] = (
            float(factor_weights.mean()) if len(factor_weights) else 0.0
        )
        factor_metrics["avg_turnover_per_bar"] = float(factor_sim["turnovers"].mean())
        factor_metrics["turnover_per_year"] = float(factor_sim["turnovers"].sum() / years)
        factor_metrics["gross_total_return"] = float(
            np.prod(1.0 + factor_sim["returns"] + factor_sim["costs"]) - 1.0
        )
        factor_metrics["annual_cost_drag"] = float(
            factor_sim["costs"].mean() * periods_per_year_value
        )
        results[f"factor_{factor_name}"] = factor_metrics
        factor_returns[factor_name] = factor_sim["returns"]
        factor_curves[factor_name] = (1.0 + factor_sim["returns"]).cumprod()
    results["cash"] = cash_metrics

    stress: dict = {}
    if args.stress:
        base = build_execution_config(args)
        scenarios = {
            "fee_5bps": (replace(base, maker_fee=0.0005, taker_fee=0.0005), args.execution_delay_bars),
            "fee_20bps": (replace(base, maker_fee=0.002, taker_fee=0.002), args.execution_delay_bars),
            "delay_1bar": (base, args.execution_delay_bars + 1),
            "slippage_5bps": (
                replace(base, slippage_bps=base.slippage_bps + 5.0),
                args.execution_delay_bars,
            ),
        }
        for name, (cfg, delay) in scenarios.items():
            stress_history, stress_info, _ = evaluate_policy(
                model, test, args, feature_cols, execution_config=cfg, action_delay=delay
            )
            stress_metrics = metrics_from_returns(
                stress_history["bar_return"].astype(float),
                periods_per_year=periods_per_year_value,
            )
            stress_metrics["avg_exposure"] = stress_info["avg_exposure"]
            stress[name] = stress_metrics

    bootstrap = {}
    if args.bootstrap > 0:
        bootstrap = {
            "rl_ppo": block_bootstrap(
                rl_returns, periods_per_year_value, args.bootstrap, args.bootstrap_block, seed + 1000
            ),
            "buy_and_hold": block_bootstrap(
                pd.Series(bh_returns), periods_per_year_value, args.bootstrap, args.bootstrap_block, seed + 2000
            ),
            "ma_trend": block_bootstrap(
                pd.Series(ma_sim["returns"]), periods_per_year_value, args.bootstrap, args.bootstrap_block, seed + 3000
            ),
        }
        for offset, (factor_name, factor_rets) in enumerate(factor_returns.items(), start=4):
            bootstrap[f"factor_{factor_name}"] = block_bootstrap(
                pd.Series(factor_rets),
                periods_per_year_value,
                args.bootstrap,
                args.bootstrap_block,
                seed + offset * 1000,
            )

    curve_data = {
        "rl_ppo": (1.0 + rl_returns.to_numpy()).cumprod(),
        "buy_and_hold": (1.0 + bh_returns).cumprod(),
        "ma_trend": (1.0 + ma_sim["returns"]).cumprod(),
    }
    for factor_name, factor_curve in factor_curves.items():
        curve_data[f"factor_{factor_name}"] = factor_curve
    curve_data["cash"] = np.ones(len(history))
    curves = pd.DataFrame(curve_data, index=pd.to_datetime(history["date"]))
    curves.index.name = "date"
    curves_path = out_dir / "data" / "equity_curves.csv"
    curves.to_csv(curves_path)

    bars = history.copy()
    bars["date"] = pd.to_datetime(bars["date"])
    bars_path = out_dir / "data" / "test_bars.csv"
    bars.to_csv(bars_path, index=False)
    trades_path = out_dir / "data" / "trades.csv"
    trades.to_csv(trades_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for col in ["rl_ppo", "buy_and_hold", "ma_trend"]:
        axes[0].plot(curves.index, curves[col], label=col, linewidth=1.5)
    for col in curves.columns:
        if col.startswith("factor_"):
            axes[0].plot(
                curves.index, curves[col], label=col, linewidth=0.9, alpha=0.65
            )
    axes[0].set_ylabel("growth of 1.0")
    axes[0].set_title(
        f"BTC-USDT spot out-of-sample equity @ {args.bar_minutes}m (seed {seed}, {args.fee:.2%} per leg)"
    )
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.3)

    axes[1].plot(pd.to_datetime(history["date"]), history["weight"], color="tab:blue", linewidth=1.2)
    axes[1].fill_between(pd.to_datetime(history["date"]), 0, history["weight"], alpha=0.2, color="tab:blue")
    axes[1].set_ylabel("BTC weight")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "figures" / "equity_curves.png"
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    exec_cfg = build_execution_config(args)
    reward_cfg = build_reward_config(args)
    summary = {
        "run_id": f"{out_dir.name}",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "algo": "PPO",
            "timesteps": args.timesteps,
            "seed": seed,
            "seeds": [seed],
            "bar_minutes": args.bar_minutes,
            "bars_per_year": periods_per_year_value,
            "window": args.window,
            "episode_length": args.episode_length,
            "ma_lookback": args.ma_lookback,
            "action_smoothing": args.action_smoothing,
            "rebalance_threshold": args.rebalance_threshold,
            "decision_interval": args.decision_interval,
            "gamma": args.gamma,
            "fee": args.fee,
            "execution_delay_bars": args.execution_delay_bars,
            "execution": {
                "maker_fee": exec_cfg.maker_fee,
                "taker_fee": exec_cfg.taker_fee,
                "entry_order_type": exec_cfg.entry_order_type,
                "exit_order_type": exec_cfg.exit_order_type,
                "slippage_bps": exec_cfg.slippage_bps,
                "limit_offset_bps": exec_cfg.limit_offset_bps,
                "stop_loss_pct": exec_cfg.stop_loss_pct,
                "fill_buffer_bps": exec_cfg.fill_buffer_bps,
                "order_refresh_threshold": exec_cfg.order_refresh_threshold,
            },
            "reward": {"mode": reward_cfg.mode, **reward_cfg.as_dict()},
            "initial_cash": args.initial_cash,
            "learning_rate": args.learning_rate,
            "ent_coef": args.ent_coef,
            "net_arch": args.net_arch,
            "train_seconds": round(train_seconds, 1),
            "features": feature_cols,
            "factor_benchmarks": {
                name: FACTOR_SPECS[name] for name in FACTOR_NAMES
            },
            "bootstrap": {"n_boot": args.bootstrap, "block_size": args.bootstrap_block},
            "stress": bool(args.stress),
        },
        "data": {
            "path": path_label(data_path),
            "bars": int(len(raw)),
            "first_date": str(raw["date"].iloc[0]),
            "last_date": str(raw["date"].iloc[-1]),
        },
        "windows": {
            "train": f"{train['date'].iloc[0]} .. {train['date'].iloc[-1]} ({len(train)} bars)",
            "test": f"{test['date'].iloc[0]} .. {test['date'].iloc[-1]} ({len(test)} bars)",
        },
        "results": results,
        "trades": trade_summary,
        "stress": stress,
        "bootstrap": bootstrap,
        "artifacts": {
            "run_dir": path_label(out_dir),
            "model": path_label(model_path),
            "scaler": path_label(scaler_path),
            "bars": path_label(bars_path),
            "trades": path_label(trades_path),
            "curves": path_label(curves_path),
            "plot": path_label(plot_path),
            "metrics": path_label(out_dir / "metrics.md"),
            "report": path_label(out_dir / "report.md"),
            "summary": path_label(out_dir / "summary.json"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_metrics(summary, out_dir / "metrics.md")
    write_report(summary, out_dir / "report.md")

    print("\n[test] out-of-sample results")
    for name, row in results.items():
        print(
            f"  {name:14s} total={row['total_return']:>8.2%}  cagr={row['cagr']:>7.2%}  "
            f"sharpe={row['sharpe']:>5.2f}  maxdd={row['max_drawdown']:>7.2%}  "
            f"calmar={row['calmar']:>5.2f}"
        )
    print(f"[saved] {out_dir}")
    return summary


def _aggregate_metric_rows(runs: list[dict], section: str, names: list[str]) -> dict:
    out: dict = {}
    for name in names:
        rows = [run[section].get(name) for run in runs if run[section].get(name)]
        if not rows:
            continue
        keys = {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        stats = {}
        for key in sorted(keys):
            values = np.asarray([float(row[key]) for row in rows if isinstance(row.get(key), (int, float))])
            if len(values) == 0:
                continue
            stats[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min": float(values.min()),
                "max": float(values.max()),
            }
        out[name] = stats
    return out


def _aggregate_table(summary: dict) -> list[str]:
    results = summary["aggregate"]["results"]
    lines = [
        "| strategy | total return | Sharpe | max DD | Calmar |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in results.items():
        total = row.get("total_return", {"mean": 0.0, "std": 0.0})
        sharpe = row.get("sharpe", {"mean": 0.0, "std": 0.0})
        dd = row.get("max_drawdown", {"mean": 0.0, "std": 0.0})
        calmar = row.get("calmar", {"mean": 0.0, "std": 0.0})
        lines.append(
            f"| {name} | {total['mean']:+.2%} ± {total['std']:.2%} | "
            f"{sharpe['mean']:.2f} ± {sharpe['std']:.2f} | "
            f"{dd['mean']:.2%} ± {dd['std']:.2%} | {calmar['mean']:.2f} |"
        )
    return lines


def _aggregate_factor_table(summary: dict) -> list[str]:
    specs = summary.get("config", {}).get("factor_benchmarks") or FACTOR_SPECS
    results = summary["aggregate"]["results"]
    lines = [
        "",
        "## Public factor benchmarks (mean across seeds)",
        "",
        "Long-only, causal weights decided on close[t] and charged the same per-leg fee; "
        "the definitions are fixed ex ante, not fitted on the test window.",
        "",
        "| strategy | definition | total return | Sharpe | max DD |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, description in specs.items():
        row = results.get(f"factor_{name}")
        if row is None:
            continue
        total = row.get("total_return", {"mean": 0.0})
        sharpe = row.get("sharpe", {"mean": 0.0})
        dd = row.get("max_drawdown", {"mean": 0.0})
        lines.append(
            f"| factor_{name} | {description} | {total['mean']:+.2%} | "
            f"{sharpe['mean']:.2f} | {dd['mean']:.2%} |"
        )
    return lines


def _per_seed_table(summary: dict) -> list[str]:
    lines = [
        "",
        "## Per-seed results",
        "",
        "| seed | total return | Sharpe | max DD | trades |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in summary["runs"]:
        row = run["results"]["rl_ppo"]
        lines.append(
            f"| {run['seed']} | {row['total_return']:+.2%} | {row['sharpe']:.2f} | "
            f"{row['max_drawdown']:.2%} | {run.get('trades', {}).get('trades', 0)} |"
        )
    return lines


def _aggregate_stress_table(summary: dict) -> list[str]:
    stress = summary["aggregate"].get("stress", {})
    if not stress:
        return []
    lines = [
        "",
        "## Stress tests (mean across seeds)",
        "",
        "| scenario | total return | Sharpe | max drawdown |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in stress.items():
        total = row.get("total_return", {"mean": 0.0})
        sharpe = row.get("sharpe", {"mean": 0.0})
        dd = row.get("max_drawdown", {"mean": 0.0})
        lines.append(f"| {name} | {total['mean']:+.2%} | {sharpe['mean']:.2f} | {dd['mean']:.2%} |")
    return lines


def write_aggregate_report(summary: dict, path: Path) -> None:
    cfg = summary["config"]
    lines = [
        f"# BTC-USDT spot RL backtest — {summary['run_id']}",
        "",
        f"- generated: {summary['generated_at']}",
        f"- data: {summary['data']['path']} ({summary['data']['first_date']} .. {summary['data']['last_date']})",
        f"- train: {summary['windows']['train']}",
        f"- test: {summary['windows']['test']} (out of sample)",
        f"- seeds: {', '.join(str(s) for s in cfg['seeds'])} ({cfg['n_seeds']} runs)",
        f"- reward: {cfg['reward']['mode']} (turnover in/out "
        f"{cfg['reward']['turnover_penalty_in']:g}/{cfg['reward']['turnover_penalty_out']:g}, "
        f"dd {cfg['reward']['drawdown_penalty']:g}, tail {cfg['reward']['tail_penalty']:g}, "
        f"ruin {cfg['reward']['ruin_penalty']:g} at {cfg['reward']['ruin_threshold']:.2%})",
        f"- execution: entry {cfg['execution']['entry_order_type']}, "
        f"exit {cfg['execution']['exit_order_type']}, "
        f"maker {cfg['execution']['maker_fee']:.4%}, taker {cfg['execution']['taker_fee']:.4%}, "
        f"delay {cfg['execution_delay_bars']} bar(s)",
        "",
        "## Aggregate results",
        "",
    ]
    lines += _aggregate_table(summary)
    lines += _aggregate_factor_table(summary)
    lines += _per_seed_table(summary)
    lines += _aggregate_stress_table(summary)
    lines += [
        "",
        "## How to read this",
        "",
        "- Mean ± standard deviation over independently trained seeds.",
        "- A single seed can look good or bad by chance; judge the mean and dispersion together.",
        "- Stress rows reuse the trained policies; they isolate execution/fee risk, not retraining.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_aggregate_metrics(summary: dict, path: Path) -> None:
    lines = ["# BTC-USDT spot RL backtest — aggregate metrics", ""]
    lines += [
        f"- seeds: {', '.join(str(s) for s in summary['config']['seeds'])}",
        f"- data: {summary['data']['path']}",
        f"- train: {summary['windows']['train']}",
        f"- test: {summary['windows']['test']}",
        "",
    ]
    lines += _aggregate_table(summary)
    lines += _aggregate_stress_table(summary)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.seeds = parse_seeds(args.seeds)
    data_path, periods_per_year_value, _bars_per_day = resolve_timeframe(args)

    run_id = make_run_id(args)
    out_dir = Path(args.out_dir) if args.out_dir is not None else ROOT / "results" / run_id
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(original_stdout, log_file)
    sys.stderr = _Tee(original_stderr, log_file)
    try:
        print(f"[run] {run_id}")
        print(f"[run] out_dir={out_dir}")
        print(f"[run] seeds={args.seeds}")

        raw = load_prices(data_path, args.fetch, args.bar_minutes)
        test_end = args.test_end or None
        validate_windows(args.train_start, args.train_end, args.test_start, test_end)
        last_bar = raw["date"].iloc[-1]
        if test_end is not None and pd.Timestamp(test_end) > last_bar + pd.Timedelta(minutes=args.bar_minutes):
            print(f"[warn] test_end {test_end} is after the last bar {last_bar}; the test window stops there")

        available_feature_cols = list(FEATURE_COLUMNS)
        default_feature_cols = list(
            COMPACT_DAILY_FEATURES
            if args.bar_minutes >= MINUTES_PER_DAY
            else COMPACT_INTRADAY_FEATURES
        )
        feature_cols = list(default_feature_cols)
        if args.features:
            requested = [name.strip() for name in args.features.split(",") if name.strip()]
            unknown = [
                name for name in requested
                if name not in available_feature_cols and name not in POSITION_FEATURE_COLUMNS
            ]
            if unknown:
                raise SystemExit(
                    f"unknown feature(s) {unknown}; valid market columns: "
                    f"{available_feature_cols}; dynamic position features: {POSITION_FEATURE_COLUMNS}"
                )
            duplicates = sorted({name for name in requested if requested.count(name) > 1})
            if duplicates:
                raise SystemExit(f"duplicate feature(s) {duplicates}")
            if not requested:
                raise SystemExit("--features was given but selected no columns")
            feature_cols = requested
        market_feature_cols = [name for name in feature_cols if name in available_feature_cols]
        try:
            featured = build_features(
                raw,
                columns=market_feature_cols,
                start=args.train_start,
                end=test_end,
            )
        except ValueError as exc:
            raise SystemExit(f"cannot build features: {exc}") from None
        print(f"[data] {data_path.name}: {len(raw)} bars @ {args.bar_minutes}m, features on "
              f"{len(featured)} bars ({featured['date'].iloc[0]} .. {featured['date'].iloc[-1]})")

        train_raw = select_window(featured, args.train_start, args.train_end)
        test_raw = select_window(featured, args.test_start, test_end)
        if len(train_raw) < 300:
            raise SystemExit(f"train window too short: {len(train_raw)} feature rows")
        if len(test_raw) < 30:
            raise SystemExit(f"test window too short: {len(test_raw)} feature rows")

        scaler = FeatureScaler.fit(train_raw, columns=market_feature_cols)
        train = scaler.transform(train_raw)
        test = scaler.transform(test_raw)
        print(f"[data] train={train['date'].iloc[0]}..{train['date'].iloc[-1]} "
              f"({len(train)} bars), test={test['date'].iloc[0]}..{test['date'].iloc[-1]} "
              f"({len(test)} bars)")

        runs = []
        for seed in args.seeds:
            seed_dir = out_dir / f"seed_{seed}"
            summary = run_seed(
                args,
                seed,
                seed_dir,
                raw,
                train,
                test,
                scaler,
                data_path,
                periods_per_year_value,
                feature_cols,
            )
            runs.append(
                {
                    "seed": seed,
                    "run_id": summary["run_id"],
                    "run_dir": path_label(seed_dir),
                    "results": summary["results"],
                    "trades": summary["trades"],
                    "stress": summary["stress"],
                    "bootstrap": summary["bootstrap"],
                }
            )


        # Re-read the first seed's config so the parent summary carries the exact
        # training/execution assumptions without duplicating them per seed.
        first_config = json.loads((out_dir / f"seed_{args.seeds[0]}" / "summary.json").read_text(encoding="utf-8"))["config"]
        parent_config = dict(first_config)
        parent_config["seed"] = None
        parent_config["seeds"] = list(args.seeds)
        parent_config["n_seeds"] = len(args.seeds)

        result_names = list(runs[0]["results"])
        for run in runs[1:]:
            for name in run["results"]:
                if name not in result_names:
                    result_names.append(name)
        aggregate = {
            "results": _aggregate_metric_rows(runs, "results", result_names),
            "stress": _aggregate_metric_rows(runs, "stress", list((runs[0].get("stress") or {}).keys())),
        }
        summary = {
            "run_id": run_id,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": parent_config,
            "data": json.loads((out_dir / f"seed_{args.seeds[0]}" / "summary.json").read_text(encoding="utf-8"))["data"],
            "windows": json.loads((out_dir / f"seed_{args.seeds[0]}" / "summary.json").read_text(encoding="utf-8"))["windows"],
            "runs": runs,
            "aggregate": aggregate,
            "artifacts": {
                "run_dir": path_label(out_dir),
                "summary": path_label(out_dir / "summary.json"),
                "metrics": path_label(out_dir / "metrics.md"),
                "report": path_label(out_dir / "report.md"),
                "log": path_label(log_path),
            },
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_aggregate_metrics(summary, out_dir / "metrics.md")
        write_aggregate_report(summary, out_dir / "report.md")

        print("\n[aggregate] mean ± std across seeds")
        for name, row in aggregate["results"].items():
            print(
                f"  {name:14s} total={row['total_return']['mean']:>8.2%} ± {row['total_return']['std']:.2%}  "
                f"sharpe={row['sharpe']['mean']:>5.2f}  maxdd={row['max_drawdown']['mean']:>7.2%}"
            )
        print(f"\n[saved] {out_dir}")
        print(f"[report] {out_dir / 'report.md'}")
        return 0
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
