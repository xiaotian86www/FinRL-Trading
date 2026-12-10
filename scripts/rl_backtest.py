#!/usr/bin/env python
"""Run a FinRL deep-RL portfolio-allocation backtest.

This is a runnable RL backtest: instead of the unavailable ML stock-selection
chain (4 hard-coded files + a DB table), it
builds a fixed, liquid large-cap universe and drives the repository's vendored
StockPortfolioEnv (src/strategies/portfolio_env.py) with FinRL's DRLAgent.

Pipeline
  1. load data/fmp_daily/<TICKER>_daily.csv (daily closes)
  2. FinRL FeatureEngineer technical indicators
  3. 252-day rolling covariance -> vol + top-k eigenvalues state
  4. train PPO / A2C / DDPG on the train window
  5. roll the test window out-of-sample, compare with SPY buy & hold

Example
  D:/miniconda/envs/finrl/python.exe scripts/rl_backtest.py \
      --train-start 2018-01-01 --train-end 2022-12-31 \
      --test-start 2023-01-01 --test-end 2024-12-31 \
      --algos ppo --timesteps 80000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "strategies"))

from finrl import config  # noqa: E402
from finrl.agents.stablebaselines3.models import DRLAgent  # noqa: E402
from finrl.meta.preprocessor.preprocessors import FeatureEngineer  # noqa: E402
from portfolio_env import StockPortfolioEnv  # noqa: E402

# SPY/QQQ files only start 2020-12 (Yahoo 5y window), so the tradable universe
# uses stocks with full 2015-06 .. 2025-10 history.  SPY is still the benchmark.
DEFAULT_TICKERS = ["AAPL", "MSFT", "JNJ", "PG", "KO", "XOM", "CVX", "WMT", "HD", "MCD"]
INDICATORS = list(config.INDICATORS)
K_EIG = 10
LOOKBACK = 252
SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "fmp_daily")
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--train-start", default="2018-01-01")
    p.add_argument("--train-end", default="2022-12-31")
    p.add_argument("--test-start", default="2023-01-01")
    p.add_argument("--test-end", default="2024-12-31")
    p.add_argument("--algos", default="ppo", help="comma separated subset of ppo,a2c,ddpg")
    p.add_argument("--timesteps", default="", help="override timesteps for every algo, e.g. 80000")
    p.add_argument("--reward-mode", choices=["return", "portfolio_value"], default="return")
    p.add_argument("--initial-amount", type=float, default=1_000_000)
    p.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        help="per-leg cost rate; total cost = rate * sum|dw| (buy and sell legs)",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rl_backtest")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_prices(data_dir: Path, tickers: list[str]) -> pd.DataFrame:
    """Load daily bars using adjusted close; fail if adj_close is absent."""
    frames = []
    for tic in tickers:
        path = data_dir / f"{tic}_daily.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing price file for {tic}: {path}")
        frame = pd.read_csv(path, parse_dates=["date"])
        if "adj_close" not in frame.columns:
            raise ValueError(
                f"{path} is missing adj_close; refusing to fall back to close"
            )
        frame = frame[["date", "open", "high", "low", "adj_close", "volume"]].copy()
        frame = frame.rename(columns={"adj_close": "close"})
        frame["tic"] = tic
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["adjcp"] = df["close"]
    df = df.drop_duplicates(["date", "tic"]).sort_values(["date", "tic"], ignore_index=True)
    return df


def align_dates(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Keep only dates on which every ticker trades (env needs rectangular slices)."""
    counts = df.groupby("date")["tic"].nunique()
    valid = counts[counts == len(tickers)].index
    return df[df["date"].isin(valid)].copy()


def add_cov_list(df: pd.DataFrame, tickers: list[str], lookback: int) -> pd.DataFrame:
    """Attach a stock_dim x stock_dim rolling covariance matrix to every date."""
    price = (
        df.pivot_table(index="date", columns="tic", values="close")
        .sort_index()
        .reindex(columns=tickers)
    )
    returns = price.pct_change()
    dates = list(price.index)
    rows = []
    for i in range(lookback, len(dates)):
        window = returns.iloc[i - lookback + 1 : i + 1].dropna()
        if len(window) < lookback // 2:
            continue
        rows.append({"date": dates[i], "cov_list": window.cov().values})
    cov = pd.DataFrame(rows)
    merged = df.merge(cov, on="date", how="inner")
    print(f"[data] covariance rows: {len(cov)} (lookback={lookback})")
    return merged


def validate_windows(train_start: str, train_end: str, test_start: str, test_end: str) -> None:
    """Fail fast on inverted or overlapping train/test windows."""
    tr_start = pd.Timestamp(train_start)
    tr_end = pd.Timestamp(train_end)
    te_start = pd.Timestamp(test_start)
    te_end = pd.Timestamp(test_end)
    if tr_start >= tr_end:
        raise SystemExit(f"train_start must be before train_end: {train_start} >= {train_end}")
    if te_start >= te_end:
        raise SystemExit(f"test_start must be before test_end: {test_start} >= {test_end}")
    if te_start <= tr_end:
        raise SystemExit(
            f"train/test overlap: test_start={test_start} <= train_end={train_end}"
        )


def build_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    validate_windows(args.train_start, args.train_end, args.test_start, args.test_end)
    df = load_prices(args.data_dir, args.tickers)
    df = align_dates(df, args.tickers)
    print(f"[data] raw rows={len(df)}, dates={df['date'].nunique()}, tickers={len(args.tickers)}")

    fe = FeatureEngineer(use_technical_indicator=True, use_turbulence=False, user_defined_feature=False)
    df = fe.preprocess_data(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=INDICATORS + ["close"])
    df = df.sort_values(["date", "tic"], ignore_index=True)
    df = add_cov_list(df, args.tickers, LOOKBACK)
    df = df.sort_values(["date", "tic"], ignore_index=True)
    print(f"[data] modelling rows={len(df)}, dates={df['date'].nunique()}")

    train_start = pd.Timestamp(args.train_start)
    train_end = pd.Timestamp(args.train_end)
    test_start = pd.Timestamp(args.test_start)
    test_end = pd.Timestamp(args.test_end)

    mask = (df["date"] >= train_start) & (df["date"] <= test_end)
    df = df[mask].copy()

    train = df[(df["date"] >= train_start) & (df["date"] <= train_end)]
    test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
    if train["date"].nunique() < LOOKBACK // 2:
        raise SystemExit(f"train window too short: {train['date'].nunique()} dates")
    if test["date"].nunique() < 10:
        raise SystemExit(f"test window too short: {test['date'].nunique()} dates")

    stock_dim = len(args.tickers)
    k_eig = min(K_EIG, stock_dim)
    if k_eig != K_EIG:
        print(f"[data] K_EIG reduced from {K_EIG} to {k_eig} (tickers={stock_dim})")
    state_space = stock_dim + k_eig + stock_dim * len(INDICATORS)
    env_kwargs = {
        "initial_amount": args.initial_amount,
        "transaction_cost_pct": args.transaction_cost,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": INDICATORS,
        "action_space": stock_dim,
        "k_eig": k_eig,
        "reward_mode": args.reward_mode,
    }
    info = {
        "tickers": args.tickers,
        "indicators": INDICATORS,
        "k_eig": k_eig,
        "state_space": state_space,
        "train_dates": [str(train["date"].min().date()), str(train["date"].max().date())],
        "test_dates": [str(test["date"].min().date()), str(test["date"].max().date())],
        "train_days": int(train["date"].nunique()),
        "test_days": int(test["date"].nunique()),
    }
    return train, test, env_kwargs, info


ALGO_PARAMS = {
    "ppo": ({"n_steps": 2048, "ent_coef": 0.005, "learning_rate": 1e-4, "batch_size": 128}, 80_000),
    "a2c": ({"n_steps": 5, "ent_coef": 0.005, "learning_rate": 2e-4}, 50_000),
    "ddpg": ({"batch_size": 128, "buffer_size": 50_000, "learning_rate": 1e-3}, 50_000),
}


def train_agent(algo: str, train: pd.DataFrame, env_kwargs: dict, timesteps: int, seed: int):
    env = StockPortfolioEnv(df=train, **env_kwargs)
    vec_env, _ = env.get_sb_env()
    agent = DRLAgent(env=vec_env)
    params, _default_steps = ALGO_PARAMS[algo]
    model = agent.get_model(model_name=algo, model_kwargs=dict(params), seed=seed, tensorboard_log=None)
    started = time.time()
    model = DRLAgent.train_model(model=model, tb_log_name=algo, total_timesteps=timesteps)
    print(f"[train] {algo}: {timesteps} steps in {time.time() - started:.1f}s")
    return model


def rollout(model, test: pd.DataFrame, env_kwargs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    env = StockPortfolioEnv(df=test, **env_kwargs)
    vec_env, obs = env.get_sb_env()
    obs = vec_env.reset()
    # n_dates is the contract current finrl's DRLAgent.DRL_prediction relies on
    # (models.py:186); using it keeps this rollout interchangeable with finrl's.
    n_steps = env.n_dates
    account = actions = None
    # SB3's DummyVecEnv resets a done environment automatically, which would wipe
    # the memory lists.  Grab them on the penultimate step, before the terminal
    # step triggers that reset (same convention as finrl's DRL_prediction).
    for i in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _rewards, dones, _info = vec_env.step(action)
        if i >= n_steps - 2:
            account = vec_env.env_method("save_asset_memory")[0]
            actions = vec_env.env_method("save_action_memory")[0]
            break
    if account is None or actions is None:
        raise RuntimeError("rollout produced no memory; check the test frame")
    return account, actions


def metrics_from_returns(returns: pd.Series) -> dict:
    returns = returns.dropna()
    equity = (1.0 + returns).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    years = max(len(returns) / 252.0, 1e-9)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(returns.std(ddof=1) * np.sqrt(252))
    sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(252)) if returns.std(ddof=1) > 0 else 0.0
    downside = returns[returns < 0].std(ddof=1)
    sortino = float(returns.mean() / downside * np.sqrt(252)) if downside and downside > 0 else 0.0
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


def benchmark_returns(data_dir: Path, dates: pd.Index, tic: str) -> pd.Series:
    frame = pd.read_csv(data_dir / f"{tic}_daily.csv", parse_dates=["date"]).set_index("date").sort_index()
    if "adj_close" not in frame.columns:
        raise ValueError(f"{tic} price file is missing adj_close; refusing to fall back to close")
    px = frame["adj_close"].reindex(dates)
    missing = px[px.isna()]
    if not missing.empty:
        preview = ", ".join(str(d.date()) for d in missing.index[:3])
        raise SystemExit(
            f"{tic} is missing {len(missing)} of {len(dates)} benchmark dates "
            f"(first: {preview}); check the benchmark CSV coverage"
        )
    return px.pct_change(fill_method=None).fillna(0.0)


def equal_weight_returns(
    df: pd.DataFrame, dates: pd.Index, cost_pct: float = 0.0
) -> pd.Series:
    """Daily-rebalanced equal weight, optionally net of turnover cost.

    Starts from the equal-weight book (so no charge for the initial purchase),
    then each day charges cost_pct * sum|target - drifted| before rebalancing
    back to 1/n.  With cost_pct=0 this is exactly rets.mean(axis=1).
    """
    px = df.pivot_table(index="date", columns="tic", values="close").sort_index()
    rets = px.pct_change().reindex(dates).fillna(0.0)
    n = rets.shape[1]
    target = np.full(n, 1.0 / n)
    weights = target.copy()
    net = []
    for row in rets.to_numpy():
        gross = float(weights @ row)
        drifted = weights * (1.0 + row)
        total = float(drifted.sum())
        if total > 0:
            drifted = drifted / total
        cost = cost_pct * float(np.abs(target - drifted).sum())
        net.append(gross - cost)
        weights = target
    return pd.Series(net, index=rets.index)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    if not args.out_dir.is_absolute():
        args.out_dir = ROOT / args.out_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, test, env_kwargs, info = build_dataset(args)
    print(f"[data] train={info['train_dates']} ({info['train_days']}d), test={info['test_dates']} ({info['test_days']}d)")

    algos = [a.strip().lower() for a in args.algos.split(",") if a.strip()]
    unknown = [a for a in algos if a not in ALGO_PARAMS]
    if unknown:
        raise SystemExit(f"unknown algos: {unknown}. choose from {sorted(ALGO_PARAMS)}")

    results = {}
    curves = {}
    for algo in algos:
        steps = int(args.timesteps) if args.timesteps else ALGO_PARAMS[algo][1]
        model = train_agent(algo, train, env_kwargs, steps, args.seed)
        model_path = args.out_dir / f"model_{algo}.zip"
        model.save(model_path)
        account, actions = rollout(model, test, env_kwargs)
        account["date"] = pd.to_datetime(account["date"])
        account = account.drop_duplicates("date").set_index("date").sort_index()
        returns = account["daily_return"].iloc[1:]
        results[algo] = metrics_from_returns(returns)
        results[algo]["timesteps"] = steps
        results[algo]["model"] = os.path.relpath(model_path, ROOT).replace(os.sep, "/")
        costs = account["transaction_cost"].reindex(returns.index)
        results[algo]["avg_daily_turnover"] = float(account["turnover"].reindex(returns.index).mean())
        results[algo]["annual_cost_drag"] = float(costs.mean() * 252)
        results[algo]["total_cost"] = float(costs.sum())
        results[algo]["gross_total_return"] = float((1.0 + account["gross_return"].reindex(returns.index)).prod() - 1.0)
        curves[algo] = (1.0 + returns).cumprod()
        actions = actions.reindex(returns.index)
        actions.index.name = "date"
        actions.to_csv(args.out_dir / f"weights_{algo}.csv")
        print(
            f"[test] {algo}: total={results[algo]['total_return']:.2%} "
            f"(gross {results[algo]['gross_total_return']:.2%}), "
            f"sharpe={results[algo]['sharpe']:.2f}, maxdd={results[algo]['max_drawdown']:.2%}, "
            f"cost={results[algo]['annual_cost_drag']:.2%}/yr, "
            f"turnover={results[algo]['avg_daily_turnover']:.3f}/day"
        )

    dates = curves[algos[0]].index
    bench_dates = pd.Index(test["date"].drop_duplicates().sort_values())
    bench = benchmark_returns(args.data_dir, bench_dates, "SPY")
    bench = bench.reindex(dates).fillna(0.0)
    eq_gross = equal_weight_returns(test, dates).fillna(0.0)
    eq = equal_weight_returns(test, dates, cost_pct=args.transaction_cost).fillna(0.0)
    results["benchmark_spy"] = metrics_from_returns(bench)
    results["benchmark_equal_weight"] = metrics_from_returns(eq_gross)
    if args.transaction_cost > 0:
        # same cost model as the RL paths, so the comparison is like-for-like
        results["benchmark_equal_weight_net"] = metrics_from_returns(eq)

    curve_df = pd.DataFrame({"SPY": (1 + bench).cumprod(), "equal_weight": (1 + eq_gross).cumprod()})
    if args.transaction_cost > 0:
        curve_df["equal_weight_net"] = (1 + eq).cumprod()
    for algo, curve in curves.items():
        curve_df[algo] = curve
    curve_df.index.name = "date"
    curve_df.to_csv(args.out_dir / "equity_curves.csv")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6))
    curve_df.plot(ax=ax, linewidth=1.4)
    ax.set_title("FinRL portfolio allocation - out-of-sample equity")
    ax.set_ylabel("growth of 1.0")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_dir / "equity_curves.png", dpi=130)
    plt.close(fig)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "train_start": args.train_start,
            "train_end": args.train_end,
            "test_start": args.test_start,
            "test_end": args.test_end,
            "initial_amount": args.initial_amount,
            "transaction_cost_pct": args.transaction_cost,
            "transaction_cost_basis": "per-leg rate * sum|dw| (buy and sell legs)",
            "reward_mode": args.reward_mode,
            "price_basis": "adj_close",
            "seed": args.seed,
        },
        "universe": info,
        "metrics": results,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2, default=float))
    print(f"[done] outputs in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
