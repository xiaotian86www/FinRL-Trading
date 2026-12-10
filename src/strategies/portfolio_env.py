"""Portfolio-allocation Gym environment with a low-rank covariance state.

This file started as a vendored fork of finrl.meta.env_portfolio_allocation.
env_portfolio (FinRL 0.3.7 / 0.3.8.1).  FinRL deleted that legacy module in
commit 3543f2f (Remove legacy portfolio allocation env and fix POE fees,
2026-12-09, v0.3.8-84), so this is now the only implementation of the k_eig /
low-rank state design.  It is deliberately self-contained: nothing here imports
from finrl.

It exists because src/strategies/fundamental_portfolio_drl.py builds a
compressed state (state_space = stock_dim + K_EIG + stock_dim * len(INDICATORS))
and passes k_eig to the environment, which upstream FinRL never supported.

The env also exposes n_dates, which the current DRLAgent.DRL_prediction
(finrl/agents/stablebaselines3/models.py:186) uses to size the rollout horizon.
Keeping the attribute makes the env usable both with scripts/rl_backtest.py's
own rollout and with finrl's DRL_prediction loop.

State layout (1-D, length must equal state_space):

    [ sqrt(diag(cov))            (stock_dim)        per-stock volatility
      top-k eigenvalues of cov   (k_eig)            covariance spectrum
      tech indicators            (stock_dim * len(tech_indicator_list)) ]

cov is the cov_list column produced by fundamental_portfolio_drl.py: one
stock_dim x stock_dim sample covariance matrix per trading date.

Deviations from the deleted upstream module (all required to run):
  * 1-D observation space with exactly state_space entries; upstream declares a
    2-D (state_space + len(tech), state_space) box that no observation matches.
  * cov_list is reduced to vol + top-k eigenvalues instead of being flattened
    into the state (upstream ignores state_space and assumes stock_dim**2).
  * k_eig keyword (default 10), so the strategy config works unchanged.
  * Data is sliced from an internally sorted frame, so the environment does not
    depend on the caller's index convention.
  * No hidden matplotlib side effects / hard-coded results/ directory.
  * turbulence column is optional (upstream indexes it unconditionally).

Reward semantics are kept from upstream (reward = new portfolio value);
pass reward_mode="return" for the smaller period return.

Transaction costs (upstream stored transaction_cost_pct but never charged it):

    drift_t    = w_{t-1} * (1 + r_t) / (1 + w_{t-1} . r_t)
    turnover_t = sum_i |w_t,i - drift_i|       # traded notional, buys + sells
    cost_t     = transaction_cost_pct * turnover_t
    return_t   = w_t . r_t - cost_t            # net, drives the equity curve

Turnover is measured against the *drifted* previous book, because the equity
curve assumes the target weights are held exactly over each period and
restoring them is a real trade.  (FinRL's stock envs get the same effect for
free by tracking shares, which drift in value.)  w_0 is the equal-weight
starting book, so day-1 turnover is the trade from equal weight into the
policy's first allocation.
save_asset_memory() exposes gross_return, transaction_cost and turnover
alongside the net daily_return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from gymnasium import Env, spaces
from stable_baselines3.common.vec_env import DummyVecEnv


class StockPortfolioEnv(Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df,
        stock_dim,
        initial_amount,
        transaction_cost_pct,
        state_space,
        action_space,
        tech_indicator_list,
        turbulence_threshold=None,
        day=0,
        k_eig=10,
        reward_mode="portfolio_value",
    ):
        super().__init__()
        if reward_mode not in ("portfolio_value", "return"):
            raise ValueError(
                f"reward_mode must be 'portfolio_value' or 'return', got {reward_mode!r}"
            )
        if k_eig < 0:
            raise ValueError(f"k_eig must be >= 0, got {k_eig}")
        if df is None or len(df) == 0:
            raise ValueError("df must be a non-empty DataFrame")

        self.day = day
        self.df = df  # kept as-is: DRL_prediction counts df.index.unique()
        self.stock_dim = int(stock_dim)
        self.initial_amount = initial_amount
        self.transaction_cost_pct = transaction_cost_pct
        self.state_space = int(state_space)
        self.tech_indicator_list = list(tech_indicator_list)
        self.turbulence_threshold = turbulence_threshold
        self.k_eig = int(k_eig)
        self.reward_mode = reward_mode
        # per-step cost accounting; see the module docstring for the formulas
        self.cost_memory = [0.0]
        self.turnover_memory = [0.0]
        self.gross_return_memory = [0.0]

        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(int(action_space),), dtype=np.float32
        )

        missing = [c for c in ("date", "tic", "close", "cov_list") if c not in df.columns]
        missing += [c for c in self.tech_indicator_list if c not in df.columns]
        if missing:
            raise ValueError(f"df is missing required columns: {sorted(set(missing))}")

        # stable date ordering + contiguous row slices; independent of df.index
        frame = df.sort_values(["date", "tic"], kind="mergesort").reset_index(drop=True)
        codes, uniques = pd.factorize(frame["date"], sort=True)
        self.dates = pd.Index(uniques)
        counts = np.bincount(codes, minlength=len(uniques))
        self._starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        self._ends = np.cumsum(counts)
        self._frame = frame
        self.n_dates = len(uniques)

        # validate that the state layout matches state_space before handing out boxes
        probe = self._state_at(0)
        if probe.size != self.state_space:
            raise ValueError(
                "state layout does not match state_space: "
                f"stock_dim={self.stock_dim} + k_eig={self.k_eig} + "
                f"stock_dim*len(tech)={self.stock_dim * len(self.tech_indicator_list)} "
                f"= {probe.size}, but state_space={self.state_space}. "
                "Check that k_eig <= stock_dim and that cov_list holds stock_dim x stock_dim."
            )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_space,), dtype=np.float32
        )

        self.reward = 0.0
        self.terminal = False
        self.portfolio_value = self.initial_amount
        self.asset_memory = [self.initial_amount]
        self.portfolio_return_memory = [0]
        self.actions_memory = [[1.0 / self.stock_dim] * self.stock_dim]
        self.date_memory = [self.dates[0]]
        self.data = self._slice(0)
        self.state = probe

    # ------------------------------------------------------------------ helpers
    def _slice(self, day: int) -> pd.DataFrame:
        return self._frame.iloc[self._starts[day] : self._ends[day]]

    def _state_at(self, day: int) -> np.ndarray:
        data = self._slice(day)
        cov = np.asarray(data["cov_list"].values[0], dtype=np.float64)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError(f"cov_list must hold square matrices, got shape {cov.shape}")
        if cov.shape[0] != self.stock_dim:
            raise ValueError(
                f"cov matrix is {cov.shape[0]}x{cov.shape[0]} but stock_dim={self.stock_dim}"
            )
        parts = [np.sqrt(np.clip(np.diag(cov), 0.0, None))]
        if self.k_eig:
            eig = np.linalg.eigvalsh(cov)[::-1][: self.k_eig]
            eig = np.clip(eig, 0.0, None)
            if eig.size < self.k_eig:
                eig = np.pad(eig, (0, self.k_eig - eig.size))
            parts.append(eig)
        if self.tech_indicator_list:
            parts.append(
                np.concatenate(
                    [
                        data[t].to_numpy(dtype=np.float64, copy=False)
                        for t in self.tech_indicator_list
                    ]
                )
            )
        return np.concatenate(parts).astype(np.float32)

    def softmax_normalization(self, actions):
        a = np.asarray(actions, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError("softmax_normalization received non-finite actions")
        a = a - a.max()
        numerator = np.exp(a)
        return numerator / numerator.sum()

    # ------------------------------------------------------------------- gym API
    def step(self, actions):
        self.terminal = self.day >= self.n_dates - 1
        if self.terminal:
            df_daily_return = pd.DataFrame(self.portfolio_return_memory, columns=["daily_return"])
            print("=================================")
            print(f"begin_total_asset:{self.asset_memory[0]}")
            print(f"end_total_asset:{self.portfolio_value}")
            if len(df_daily_return) > 1 and df_daily_return["daily_return"].std() != 0:
                sharpe = (
                    (252**0.5)
                    * df_daily_return["daily_return"].mean()
                    / df_daily_return["daily_return"].std()
                )
                print("Sharpe: ", sharpe)
            print("=================================")
            return self.state, self.reward, True, False, {}

        prev_weights = np.asarray(self.actions_memory[-1], dtype=np.float64)
        weights = self.softmax_normalization(actions)
        last_day = self.data

        self.day += 1
        self.data = self._slice(self.day)
        self.state = self._state_at(self.day)

        if self.turbulence_threshold is not None and "turbulence" in self.data.columns:
            self.turbulence = float(self.data["turbulence"].values[0])
            if self.turbulence >= self.turbulence_threshold:
                weights = np.zeros(self.stock_dim)

        # record what is actually held, i.e. after any turbulence override
        self.actions_memory.append(weights)

        asset_returns = self.data["close"].to_numpy() / last_day["close"].to_numpy() - 1.0
        gross_return = float(np.sum(asset_returns * weights))
        # the book that was held coming into this period drifted with the same
        # asset returns; restoring the new target weights from that drifted book
        # is the notional that actually has to be traded
        drift = float(1.0 + np.sum(prev_weights * asset_returns))
        if drift > 0:
            drifted_weights = prev_weights * (1.0 + asset_returns) / drift
        else:
            drifted_weights = prev_weights
        # traded notional: every unit bought or sold counts once, i.e. one-way
        # turnover * 2 under the 0.5*sum|dw| convention used elsewhere
        turnover = float(np.abs(weights - drifted_weights).sum())
        cost = float(self.transaction_cost_pct) * turnover
        net_return = gross_return - cost
        self.portfolio_value = self.portfolio_value * (1.0 + net_return)

        self.gross_return_memory.append(gross_return)
        self.cost_memory.append(cost)
        self.turnover_memory.append(turnover)
        self.portfolio_return_memory.append(net_return)
        self.date_memory.append(self.dates[self.day])
        self.asset_memory.append(self.portfolio_value)

        if self.reward_mode == "return":
            self.reward = net_return
        else:
            self.reward = self.portfolio_value
        return self.state, self.reward, self.terminal, False, {}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.day = 0
        self.data = self._slice(0)
        self.state = self._state_at(0)
        self.portfolio_value = self.initial_amount
        self.reward = 0.0
        self.terminal = False
        self.asset_memory = [self.initial_amount]
        self.portfolio_return_memory = [0]
        self.gross_return_memory = [0]
        self.cost_memory = [0.0]
        self.turnover_memory = [0.0]
        self.actions_memory = [[1.0 / self.stock_dim] * self.stock_dim]
        self.date_memory = [self.dates[0]]
        return self.state, {}

    def render(self):
        return self.state

    # ------------------------------------------------------------------- memory
    def save_asset_memory(self):
        return pd.DataFrame(
            {
                "date": self.date_memory,
                "daily_return": self.portfolio_return_memory,
                "gross_return": self.gross_return_memory,
                "transaction_cost": self.cost_memory,
                "turnover": self.turnover_memory,
            }
        )

    def save_action_memory(self):
        df_actions = pd.DataFrame(self.actions_memory)
        df_actions.columns = self.data["tic"].values
        df_actions.index = pd.Index(self.date_memory)
        return df_actions

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        return e, e.reset()
