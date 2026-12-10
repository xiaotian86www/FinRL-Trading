#!/usr/bin/env python
"""Train a PPO agent on BTC-USDT spot and backtest it out of sample.

Pipeline
  1. load (or optionally fetch) Binance daily BTCUSDT bars
  2. build causal technical features and z-score them on the train window only
  3. train PPO on the train window with random 365-day episodes
  4. walk the test window once, long-only with fees, and compare against
     buy-and-hold, cash and a 200-day moving-average trend rule
  5. write a self-contained run directory under results/<date>_<time>_seed<seed>/

Example
  D:/miniconda/envs/finrl/python.exe scripts/rl_btc_backtest.py \
      --train-start 2019-01-01 --train-end 2023-12-31 \
      --test-start 2024-01-01 --test-end 2026-12-09 \
      --timesteps 200000 --fee 0.001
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
    FEATURE_COLUMNS,
    TRADING_DAYS,
    BTCPositionEnv,
    FeatureScaler,
    build_features,
)

DEFAULT_DATA = ROOT / "data" / "crypto" / "BTCUSDT_1d.csv"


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
    if args.action_smoothing != 1.0:
        run_id += "_smooth" + f"{args.action_smoothing:g}".replace(".", "p")
    return run_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--fetch", action="store_true", help="download the CSV first if it is missing")
    p.add_argument("--train-start", default="2019-01-01")
    p.add_argument("--train-end", default="2023-12-31")
    p.add_argument("--test-start", default="2024-01-01")
    p.add_argument("--test-end", default="")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--episode-length", type=int, default=365)
    p.add_argument("--fee", type=float, default=0.001, help="per-leg fee on traded notional (0.001 = 10 bps)")
    p.add_argument("--initial-cash", type=float, default=100_000.0)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--net-arch", default="128,128")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads (0 = leave default)")
    p.add_argument(
        "--action-smoothing",
        type=float,
        default=1.0,
        help="fraction of the way to the requested weight moved per day (1.0 = no smoothing)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="run directory (default: results/<YYYY-MM-DD_HHMMSS>_seed<seed>[_smooth<alpha>])",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prices(path: Path, fetch: bool) -> pd.DataFrame:
    if not path.exists() and fetch:
        from fetch_btc_usdt import fetch_klines

        path.parent.mkdir(parents=True, exist_ok=True)
        frame = fetch_klines("BTCUSDT", "2017-08-17", pd.Timestamp.utcnow().strftime("%Y-%m-%d"), "1d", 30.0, 4)
        frame.to_csv(path, index=False, date_format="%Y-%m-%d")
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


def validate_windows(train_start: str, train_end: str, test_start: str, test_end: str) -> None:
    tr_start, tr_end = pd.Timestamp(train_start), pd.Timestamp(train_end)
    te_start, te_end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    if tr_start >= tr_end:
        raise SystemExit(f"train_start must be before train_end: {train_start} >= {train_end}")
    if te_start >= te_end:
        raise SystemExit(f"test_start must be before test_end: {test_start} >= {test_end}")
    if te_start <= tr_end:
        raise SystemExit(f"train/test overlap: test_start={test_start} <= train_end={train_end}")


def metrics_from_returns(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> dict:
    """Standard performance metrics for a daily net-return series."""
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


def train_ppo(args, train: pd.DataFrame):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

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
    )
    env = Monitor(env)
    arch = [int(x) for x in args.net_arch.split(",") if x.strip()]
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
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


def evaluate_policy(model, test: pd.DataFrame, args) -> tuple[pd.DataFrame, dict]:
    env = BTCPositionEnv(
        test,
        window=args.window,
        fee=args.fee,
        initial_cash=args.initial_cash,
        random_start=False,
        episode_length=None,
        action_smoothing=args.action_smoothing,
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
    return [
        f"- generated: {summary['generated_at']}",
        f"- data: {summary['data']['path']} ({summary['data']['first_date']} .. {summary['data']['last_date']})",
        f"- train: {summary['windows']['train']}",
        f"- test: {summary['windows']['test']} (out of sample)",
        f"- fee: {summary['config']['fee']:.4%} per leg, long-only spot, no leverage",
        f"- action smoothing: {summary['config'].get('action_smoothing', 1.0):g}",
    ]


def _metrics_table(summary: dict) -> list[str]:
    lines = [
        "| strategy | total return | CAGR | Sharpe | Sortino | max DD | Calmar | win rate | exposure | cost/yr |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary["results"].items():
        lines.append(
            "| {name} | {total:.2%} | {cagr:.2%} | {sharpe:.2f} | {sortino:.2f} | {dd:.2%} | "
            "{calmar:.2f} | {win:.2%} | {exposure:.2f} | {cost:.2%} |".format(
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
    ma = summary["results"]["ma200_trend"]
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
        "- Against the MA200 trend rule: PPO {rl:+.2%} vs {ma:+.2%} ({d_ma:+.2f} pp), "
        "Sharpe {rs:.2f} vs {ms:.2f}, max drawdown {rd:.2%} vs {md:.2%}.".format(
            rl=rl["total_return"],
            ma=ma["total_return"],
            d_ma=100.0 * (rl["total_return"] - ma["total_return"]),
            rs=rl["sharpe"],
            ms=ma["sharpe"],
            rd=rl["max_drawdown"],
            md=ma["max_drawdown"],
        ),
        "- Average daily turnover {to:.1%}; annual fee drag {cost:.2%}. "
        "Treat the fee assumption as a first-order input.".format(
            to=rl.get("avg_daily_turnover", 0.0),
            cost=rl.get("annual_cost_drag", 0.0),
        ),
        "",
        "## Caveats",
        "",
        "- Single chronological split; no walk-forward or regime-robustness test.",
        "- Daily close execution; no slippage, spread or market impact.",
        "- PPO is sensitive to the random seed and hyperparameters; rerun with other --seed values.",
        "- High turnover makes the result sensitive to fees and execution delays.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    data_path = args.data if args.data.is_absolute() else ROOT / args.data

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

    raw = load_prices(data_path, args.fetch)
    test_end = args.test_end or str(raw["date"].iloc[-1].date())
    validate_windows(args.train_start, args.train_end, args.test_start, test_end)
    if pd.Timestamp(test_end) > raw["date"].iloc[-1]:
        raise SystemExit(f"test_end {test_end} is after the last bar {raw['date'].iloc[-1].date()}")

    featured = build_features(raw)
    print(f"[data] {data_path.name}: {len(raw)} bars, features on {len(featured)} bars "
          f"({featured['date'].iloc[0].date()} .. {featured['date'].iloc[-1].date()})")

    train_raw = featured[(featured["date"] >= args.train_start) & (featured["date"] <= args.train_end)]
    test_raw = featured[(featured["date"] >= args.test_start) & (featured["date"] <= test_end)]
    if len(train_raw) < 300:
        raise SystemExit(f"train window too short: {len(train_raw)} feature rows")
    if len(test_raw) < 30:
        raise SystemExit(f"test window too short: {len(test_raw)} feature rows")

    scaler = FeatureScaler.fit(train_raw)
    train = scaler.transform(train_raw)
    test = scaler.transform(test_raw)
    print(f"[data] train={train['date'].iloc[0].date()}..{train['date'].iloc[-1].date()} "
          f"({len(train)} bars), test={test['date'].iloc[0].date()}..{test['date'].iloc[-1].date()} "
          f"({len(test)} bars)")

    model, train_seconds = train_ppo(args, train)
    model_dir = out_dir / "model"
    model_path = model_dir / "ppo_btcusdt.zip"
    model.save(model_path)
    scaler_path = model_dir / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")

    history, eval_info = evaluate_policy(model, test, args)
    rl_returns = history["daily_return"].astype(float)
    rl_metrics = metrics_from_returns(rl_returns)
    rl_metrics["avg_exposure"] = eval_info["avg_exposure"]
    rl_metrics["avg_daily_turnover"] = float(history["turnover"].mean())
    rl_metrics["annual_cost_drag"] = float(history["transaction_cost"].mean() * TRADING_DAYS)
    rl_metrics["total_cost"] = float(history["transaction_cost"].sum())

    # The env's first observation needs window bars, so its first tradable bar
    # is test[window-1].  Align every benchmark to that same start.
    full_prices = test["close"].to_numpy(dtype=float)
    eval_start = args.window - 1
    prices = full_prices[eval_start:]
    bh_returns = buy_and_hold_returns(prices, args.fee)
    bh_metrics = metrics_from_returns(pd.Series(bh_returns))
    bh_metrics["avg_exposure"] = 1.0

    # Warm the 200-day average on pre-test history so the MA rule is not stuck
    # in cash for its first 200 test bars.
    context_prices = featured.loc[featured["date"] <= test_end, "close"].to_numpy(dtype=float)
    ma_all = ma_trend_targets(context_prices, lookback=200)[-(len(test) - 1) :]
    ma_targets = ma_all[eval_start:]
    ma_sim = simulate_target_weights(prices, ma_targets, args.fee)
    ma_metrics = metrics_from_returns(pd.Series(ma_sim["returns"]))
    ma_metrics["avg_exposure"] = float(ma_targets.mean())
    ma_metrics["avg_daily_turnover"] = float(ma_sim["turnovers"].mean())
    ma_metrics["annual_cost_drag"] = float(ma_sim["costs"].mean() * TRADING_DAYS)

    cash_returns = np.zeros(len(history), dtype=float)
    cash_metrics = metrics_from_returns(pd.Series(cash_returns))

    results = {
        "rl_ppo": rl_metrics,
        "buy_and_hold": bh_metrics,
        "ma200_trend": ma_metrics,
        "cash": cash_metrics,
    }

    curves = pd.DataFrame(
        {
            "rl_ppo": (1.0 + rl_returns.to_numpy()).cumprod(),
            "buy_and_hold": (1.0 + bh_returns).cumprod(),
            "ma200_trend": (1.0 + ma_sim["returns"]).cumprod(),
            "cash": np.ones(len(history)),
        },
        index=pd.to_datetime(history["date"]),
    )
    curves.index.name = "date"
    data_dir = out_dir / "data"
    curves_path = data_dir / "equity_curves.csv"
    curves.to_csv(curves_path)

    daily = history.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily_path = data_dir / "test_daily.csv"
    daily.to_csv(daily_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for col in ["rl_ppo", "buy_and_hold", "ma200_trend"]:
        axes[0].plot(curves.index, curves[col], label=col, linewidth=1.5)
    axes[0].set_ylabel("growth of 1.0")
    axes[0].set_title("BTC-USDT spot out-of-sample equity (10 bps per leg)")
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

    summary = {
        "run_id": run_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "algo": "PPO",
            "timesteps": args.timesteps,
            "seed": args.seed,
            "window": args.window,
            "episode_length": args.episode_length,
            "action_smoothing": args.action_smoothing,
            "fee": args.fee,
            "initial_cash": args.initial_cash,
            "learning_rate": args.learning_rate,
            "ent_coef": args.ent_coef,
            "net_arch": args.net_arch,
            "train_seconds": round(train_seconds, 1),
            "features": FEATURE_COLUMNS,
        },
        "data": {
            "path": path_label(data_path),
            "bars": int(len(raw)),
            "first_date": str(raw["date"].iloc[0].date()),
            "last_date": str(raw["date"].iloc[-1].date()),
        },
        "windows": {
            "train": f"{train['date'].iloc[0].date()} .. {train['date'].iloc[-1].date()} ({len(train)} bars)",
            "test": f"{test['date'].iloc[0].date()} .. {test['date'].iloc[-1].date()} ({len(test)} bars)",
        },
        "results": results,
        "artifacts": {
            "run_dir": path_label(out_dir),
            "model": path_label(model_path),
            "scaler": path_label(scaler_path),
            "daily": path_label(daily_path),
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
