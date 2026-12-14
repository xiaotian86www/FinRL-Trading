#!/usr/bin/env python
"""Train a PPO agent on BTC-USDT spot and backtest it out of sample.

Pipeline
  1. load (or optionally fetch) Binance BTCUSDT klines (15-minute by default, any
     bar size dividing 1440 minutes via --bar-minutes)
  2. build causal technical features and z-score them on the train window only
  3. train PPO on the train window with random fixed-length episodes
  4. walk the test window once, long-only with fees, and compare against
     buy-and-hold, cash and a moving-average trend rule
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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from btc_env import (  # noqa: E402
    MINUTES_PER_DAY,
    BTCPositionEnv,
    FeatureScaler,
    build_features,
    feature_columns,
    periods_per_year,
)
from execution import ExecutionConfig  # noqa: E402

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
    "trend50",
    "dd30",
]
COMPACT_INTRADAY_FEATURES = [
    "ret1",
    "ret1h",
    "ret4h",
    "ret1d",
    "vol1d",
    "rsi14",
    "macd_hist",
    "bb_pctb",
    "atr14",
    "trend5d",
    "dd1d",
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


def make_run_id(args: argparse.Namespace) -> str:
    run_id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_seed{args.seed}"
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--features",
        default=None,
        help="comma-separated feature columns to feed the policy; defaults to the "
        "compact default set (calendar columns and the volume z-score are available "
        "but not selected by default)",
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
    p.add_argument("--limit-offset-bps", type=float, default=10.0, help="entry limit offset below the decision close")
    p.add_argument("--slippage-bps", type=float, default=0.0, help="adverse slippage on market/stop fills")
    p.add_argument("--stop-loss-pct", type=float, default=0.0, help="protective stop below average entry; 0 disables")
    p.add_argument("--order-ttl", type=int, default=4, help="bars an unfilled entry limit stays alive")
    p.add_argument("--fill-buffer-bps", type=float, default=0.0, help="extra limit-trigger buffer")
    p.add_argument(
        "--order-refresh-threshold",
        type=float,
        default=0.02,
        help="re-place a resting entry only when the target moves more than this",
    )
    p.add_argument("--initial-cash", type=float, default=100_000.0)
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


def build_execution_config(args: argparse.Namespace) -> ExecutionConfig:
    """Build the order-execution config shared by training and evaluation."""
    fee = float(getattr(args, "fee", 0.001))
    maker_fee = getattr(args, "maker_fee", None)
    taker_fee = getattr(args, "taker_fee", None)
    return ExecutionConfig(
        maker_fee=fee if maker_fee is None else maker_fee,
        taker_fee=fee if taker_fee is None else taker_fee,
        entry_order_type=getattr(args, "entry_order_type", "limit"),
        slippage_bps=getattr(args, "slippage_bps", 0.0),
        limit_offset_bps=getattr(args, "limit_offset_bps", 10.0),
        stop_loss_pct=getattr(args, "stop_loss_pct", 0.0),
        order_ttl=getattr(args, "order_ttl", 4),
        fill_buffer_bps=getattr(args, "fill_buffer_bps", 0.0),
        order_refresh_threshold=getattr(args, "order_refresh_threshold", 0.02),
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


def train_ppo(args, train: pd.DataFrame, feature_cols: list[str]):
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
        seed=args.seed,
        device="cpu",
        verbose=1,
        tensorboard_log=None,
    )
    started = time.time()
    model.learn(total_timesteps=args.timesteps)
    elapsed = time.time() - started
    print(f"[train] PPO {args.timesteps} steps in {elapsed:.1f}s ({args.timesteps / elapsed:.0f} steps/s)")
    return model, elapsed


def evaluate_policy(model, test: pd.DataFrame, args, feature_cols: list[str]) -> tuple[pd.DataFrame, dict]:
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
        execution_config=build_execution_config(args),
    )
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, _info = env.step(action)
        done = terminated or truncated
    history = env.history()
    # First recorded return is the bar after the observation warm-up.
    first_bar = env.start_t + 1
    history["btc_close"] = env.close[first_bar : first_bar + len(history)]
    history["equity"] = env.equities
    return history, {"avg_exposure": float(history["weight"].mean())}


def _summary_header(summary: dict) -> list[str]:
    cfg = summary["config"]
    return [
        f"- generated: {summary['generated_at']}",
        f"- data: {summary['data']['path']} ({summary['data']['first_date']} .. {summary['data']['last_date']})",
        f"- train: {summary['windows']['train']}",
        f"- test: {summary['windows']['test']} (out of sample)",
        f"- bar size: {cfg['bar_minutes']} minutes ({cfg['bars_per_year']} bars/year, 24/7)",
        f"- fee: {cfg['fee']:.4%} per leg, long-only spot, no leverage",
        (
            f"- execution: entry {cfg['execution']['entry_order_type']}, "
            f"maker {cfg['execution']['maker_fee']:.4%}, taker {cfg['execution']['taker_fee']:.4%}, "
            f"limit offset {cfg['execution']['limit_offset_bps']:g} bps, "
            f"stop {cfg['execution']['stop_loss_pct']:.2%}"
        ),
        f"- window: {cfg['window']} bars; episode length: {cfg['episode_length']} bars",
        f"- rebalance: every {cfg['decision_interval']} bar(s), no-trade band "
        f"{cfg['rebalance_threshold']:.2%}, action smoothing {cfg['action_smoothing']:g}",
        f"- gamma: {cfg['gamma']:g}; MA-trend lookback: {cfg['ma_lookback']} bars",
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


def write_metrics(summary: dict, path: Path) -> None:
    lines = ["# BTC-USDT spot RL backtest — metrics", ""]
    lines += _summary_header(summary)
    lines += [""] + _metrics_table(summary)
    lines += [
        "",
        "Notes: all strategies start at 1.0 on the first test bar and pay the same per-leg fee.",
        "Buy-and-hold pays one entry fee; the RL and MA rules pay on every rebalance.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(summary: dict, path: Path) -> None:
    rl = summary["results"]["rl_ppo"]
    bh = summary["results"]["buy_and_hold"]
    ma = summary["results"]["ma_trend"]
    lines = [
        f"# BTC-USDT spot RL backtest — {summary['run_id']}",
        "",
    ]
    lines += _summary_header(summary)
    lines += [
        "",
        "## Results",
        "",
    ]
    lines += _metrics_table(summary)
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
        "- The MA rule earns {mag:+.2%} before fees (PPO gross {rlg:+.2%}) but trades "
        "{mato:.0f}x notional per year; its fee drag is {mac:.2%}/yr vs {rlc:.2%}/yr for PPO. "
        "The net gap is therefore mainly a trading-frequency/fee effect, not a stronger "
        "MA signal.".format(
            mag=ma.get("gross_total_return", ma["total_return"]),
            rlg=rl.get("gross_total_return", rl["total_return"]),
            mato=ma.get("turnover_per_year", 0.0),
            mac=ma.get("annual_cost_drag", 0.0),
            rlc=rl.get("annual_cost_drag", 0.0),
        ),
        "- Average turnover per bar {to:.2%}; annual fee drag {cost:.2%}. "
        "Treat the fee assumption as a first-order input.".format(
            to=rl.get("avg_turnover_per_bar", 0.0),
            cost=rl.get("annual_cost_drag", 0.0),
        ),
        "",
        "## Caveats",
        "",
        "- Single chronological split; no walk-forward or regime-robustness test.",
        "- Orders decided at bar close and filled on the next bar; no spread or market impact.",
        "- PPO is sensitive to the random seed and hyperparameters; rerun with other --seed values.",
        "- High turnover makes the result sensitive to fees and execution delays.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    data_path, periods_per_year_value, bars_per_day = resolve_timeframe(args)
    set_seed(args.seed)

    run_id = make_run_id(args)
    out_dir = Path(args.out_dir) if args.out_dir is not None else ROOT / "results" / run_id
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir = out_dir.resolve()
    for sub in ("model", "data", "figures", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "logs" / "run.log"
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print(f"[run] {run_id}")
    print(f"[run] out_dir={out_dir}")

    raw = load_prices(data_path, args.fetch, args.bar_minutes)
    test_end = args.test_end or None
    validate_windows(args.train_start, args.train_end, args.test_start, test_end)
    last_bar = raw["date"].iloc[-1]
    if test_end is not None and pd.Timestamp(test_end) > last_bar + pd.Timedelta(minutes=args.bar_minutes):
        print(f"[warn] test_end {test_end} is after the last bar {last_bar}; the test window stops there")

    available_feature_cols = feature_columns(args.bar_minutes)
    feature_cols = list(
        COMPACT_DAILY_FEATURES
        if args.bar_minutes >= MINUTES_PER_DAY
        else COMPACT_INTRADAY_FEATURES
    )
    if args.features:
        requested = [name.strip() for name in args.features.split(",") if name.strip()]
        unknown = [name for name in requested if name not in available_feature_cols]
        if unknown:
            raise SystemExit(
                f"unknown feature(s) {unknown}; valid columns for {args.bar_minutes}m: "
                f"{available_feature_cols}"
            )
        if not requested:
            raise SystemExit("--features was given but selected no columns")
        feature_cols = requested
    try:
        featured = build_features(
            raw,
            bar_minutes=args.bar_minutes,
            columns=feature_cols,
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

    scaler = FeatureScaler.fit(train_raw, columns=feature_cols)
    train = scaler.transform(train_raw)
    test = scaler.transform(test_raw)
    print(f"[data] train={train['date'].iloc[0]}..{train['date'].iloc[-1]} "
          f"({len(train)} bars), test={test['date'].iloc[0]}..{test['date'].iloc[-1]} "
          f"({len(test)} bars)")

    model, train_seconds = train_ppo(args, train, feature_cols)
    model_dir = out_dir / "model"
    model_path = model_dir / "ppo_btcusdt.zip"
    model.save(model_path)
    scaler_path = model_dir / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")

    history, eval_info = evaluate_policy(model, test, args, feature_cols)
    rl_returns = history["bar_return"].astype(float)
    years = max(len(history) / periods_per_year_value, 1e-9)
    rl_metrics = metrics_from_returns(rl_returns, periods_per_year=periods_per_year_value)
    rl_metrics["avg_exposure"] = eval_info["avg_exposure"]
    rl_metrics["avg_turnover_per_bar"] = float(history["turnover"].mean())
    rl_metrics["turnover_per_year"] = float(history["turnover"].sum() / years)
    rl_metrics["gross_total_return"] = float(np.prod(1.0 + history["gross_return"].to_numpy()) - 1.0)
    rl_metrics["annual_cost_drag"] = float(history["transaction_cost"].mean() * periods_per_year_value)
    rl_metrics["total_cost"] = float(history["transaction_cost"].sum())

    # The env's first observation needs window bars, so its first tradable bar
    # is test[window-1].  Align every benchmark to that same start.
    full_prices = test["close"].to_numpy(dtype=float)
    eval_start = args.window - 1
    prices = full_prices[eval_start:]
    bh_returns = buy_and_hold_returns(prices, args.fee)
    bh_metrics = metrics_from_returns(pd.Series(bh_returns), periods_per_year=periods_per_year_value)
    bh_metrics["avg_exposure"] = 1.0
    bh_metrics["turnover_per_year"] = 1.0 / years

    # Warm the moving average on pre-test history so the MA rule is not stuck
    # in cash for its first lookback bars.
    context = raw if test_end is None else raw.loc[raw["date"] < pd.Timestamp(test_end)]
    context_prices = context["close"].to_numpy(dtype=float)
    ma_all = ma_trend_targets(context_prices, lookback=args.ma_lookback)[-(len(test) - 1) :]
    ma_targets = ma_all[eval_start:]
    ma_sim = simulate_target_weights(prices, ma_targets, args.fee)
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
        "cash": cash_metrics,
    }

    curves = pd.DataFrame(
        {
            "rl_ppo": (1.0 + rl_returns.to_numpy()).cumprod(),
            "buy_and_hold": (1.0 + bh_returns).cumprod(),
            "ma_trend": (1.0 + ma_sim["returns"]).cumprod(),
            "cash": np.ones(len(history)),
        },
        index=pd.to_datetime(history["date"]),
    )
    curves.index.name = "date"
    data_dir = out_dir / "data"
    curves_path = data_dir / "equity_curves.csv"
    curves.to_csv(curves_path)

    bars = history.copy()
    bars["date"] = pd.to_datetime(bars["date"])
    bars_path = data_dir / "test_bars.csv"
    bars.to_csv(bars_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for col in ["rl_ppo", "buy_and_hold", "ma_trend"]:
        axes[0].plot(curves.index, curves[col], label=col, linewidth=1.5)
    axes[0].set_ylabel("growth of 1.0")
    axes[0].set_title(
        f"BTC-USDT spot out-of-sample equity @ {args.bar_minutes}m ({args.fee:.2%} per leg)"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(pd.to_datetime(history["date"]), history["weight"], color="tab:blue", linewidth=1.2)
    axes[1].fill_between(pd.to_datetime(history["date"]), 0, history["weight"], alpha=0.2, color="tab:blue")
    axes[1].set_ylabel("BTC weight")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    figures_dir = out_dir / "figures"
    plot_path = figures_dir / "equity_curves.png"
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    exec_cfg = build_execution_config(args)
    summary = {
        "run_id": run_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "algo": "PPO",
            "timesteps": args.timesteps,
            "seed": args.seed,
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
            "execution": {
                "maker_fee": exec_cfg.maker_fee,
                "taker_fee": exec_cfg.taker_fee,
                "entry_order_type": exec_cfg.entry_order_type,
                "slippage_bps": exec_cfg.slippage_bps,
                "limit_offset_bps": exec_cfg.limit_offset_bps,
                "stop_loss_pct": exec_cfg.stop_loss_pct,
                "order_ttl": exec_cfg.order_ttl,
                "fill_buffer_bps": exec_cfg.fill_buffer_bps,
                "order_refresh_threshold": exec_cfg.order_refresh_threshold,
            },
            "initial_cash": args.initial_cash,
            "learning_rate": args.learning_rate,
            "ent_coef": args.ent_coef,
            "net_arch": args.net_arch,
            "train_seconds": round(train_seconds, 1),
            "features": feature_cols,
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
        "artifacts": {
            "run_dir": path_label(out_dir),
            "model": path_label(model_path),
            "scaler": path_label(scaler_path),
            "bars": path_label(bars_path),
            "curves": path_label(curves_path),
            "plot": path_label(plot_path),
            "metrics": path_label(out_dir / "metrics.md"),
            "report": path_label(out_dir / "report.md"),
            "summary": path_label(out_dir / "summary.json"),
            "log": path_label(log_path),
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_metrics(summary, out_dir / "metrics.md")
    write_report(summary, out_dir / "report.md")

    print("\n[test] out-of-sample results")
    for name, row in results.items():
        print(
            f"  {name:14s} total={row['total_return']:>8.2%}  cagr={row['cagr']:>7.2%}  "
            f"sharpe={row['sharpe']:>5.2f}  maxdd={row['max_drawdown']:>7.2%}  "
            f"calmar={row['calmar']:>5.2f}"
        )
    print(f"\n[saved] {out_dir}")
    print(f"[log]   {log_path}")

    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
