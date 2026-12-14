"""Reward configuration and per-step decomposition for the BTC environment.

The base term is still a scaled log utility of the bar's net return.  Unlike the
old R0/R1 pair, the return is floored near -1 instead of clipped at -50%, so a
ruined account cannot look identical to a 50% loss.  Optional terms target the
behaviour that actually matters for this strategy:

- asymmetric turnover: entry/increase is more expensive than exit/reduce
- drawdown: a level penalty after a threshold, plus an optional per-bar
  duration penalty while the account stays underwater
- trade close: MAE and holding-time penalties, charged once when a round trip
  ends
- trade close: CVaR-style penalty when the realised trade return is below the
  prior trade-return quantile
- ruin: terminal penalty when equity falls below a fraction of initial cash

All penalties are expressed in reward units and are charged after the transition
that caused them, so the reward remains causal.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardConfig:
    """Immutable reward coefficients shared by training and evaluation."""

    scaling: float = 10.0

    # Asymmetric weight-change penalties.  A rising target is an entry/add; a
    # falling target is a reduction/exit, which should be cheaper.
    turnover_penalty_in: float = 0.0
    turnover_penalty_out: float = 0.0

    # Drawdown level and duration terms.
    drawdown_penalty: float = 0.0
    drawdown_duration_penalty: float = 0.0
    dd_threshold: float = 0.0

    # Trade-level tail term.  tail_window counts closed trades, not bars.
    tail_penalty: float = 0.0
    tail_quantile: float = 0.05
    tail_window: int = 200

    # Trade-close path terms.
    mae_penalty: float = 0.0
    time_penalty: float = 0.0
    target_bars: int = 0

    # Ruin term.  ruin_threshold=0 disables both the penalty and termination.
    ruin_penalty: float = 0.0
    ruin_threshold: float = 0.0

    # The log term is floored just above -1 so ruin remains distinguishable from
    # an ordinary loss.  The upper bound only keeps a single bar finite.
    net_floor: float = -0.999
    net_ceiling: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "scaling",
            "turnover_penalty_in",
            "turnover_penalty_out",
            "drawdown_penalty",
            "drawdown_duration_penalty",
            "tail_penalty",
            "mae_penalty",
            "time_penalty",
            "ruin_penalty",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.scaling <= 0.0:
            raise ValueError("scaling must be positive")
        if not 0.0 <= float(self.dd_threshold) < 1.0:
            raise ValueError("dd_threshold must be in [0, 1)")
        if not 0.0 < float(self.tail_quantile) < 0.5:
            raise ValueError("tail_quantile must be in (0, 0.5)")
        if int(self.tail_window) < 20:
            raise ValueError("tail_window must be >= 20 closed trades")
        if int(self.target_bars) < 0:
            raise ValueError("target_bars must be >= 0")
        if self.time_penalty > 0.0 and int(self.target_bars) <= 0:
            raise ValueError("time_penalty requires target_bars > 0")
        if not 0.0 <= float(self.ruin_threshold) < 1.0:
            raise ValueError("ruin_threshold must be in [0, 1)")
        if not -1.0 < float(self.net_floor) < 0.0:
            raise ValueError("net_floor must be in (-1, 0)")
        if float(self.net_ceiling) <= float(self.net_floor):
            raise ValueError("net_ceiling must be greater than net_floor")

    @property
    def is_shaped(self) -> bool:
        return any(
            (
                self.turnover_penalty_in > 0.0,
                self.turnover_penalty_out > 0.0,
                self.drawdown_penalty > 0.0,
                self.drawdown_duration_penalty > 0.0,
                self.tail_penalty > 0.0,
                self.mae_penalty > 0.0,
                self.time_penalty > 0.0,
                self.ruin_penalty > 0.0,
                self.ruin_threshold > 0.0,
            )
        )

    @property
    def mode(self) -> str:
        """Short label used in summaries."""
        if not self.is_shaped:
            return "r0"
        cost_aware = any(
            (
                self.turnover_penalty_in > 0.0,
                self.turnover_penalty_out > 0.0,
                self.ruin_penalty > 0.0,
                self.ruin_threshold > 0.0,
                self.mae_penalty > 0.0,
                self.time_penalty > 0.0,
            )
        )
        return "r2_cost_aware" if cost_aware else "r1_risk"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RewardBreakdown:
    """One bar's reward split into its economically meaningful parts."""

    base: float = 0.0
    turnover: float = 0.0
    drawdown: float = 0.0
    tail: float = 0.0
    mae: float = 0.0
    time: float = 0.0
    ruin: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.base
            + self.turnover
            + self.drawdown
            + self.tail
            + self.mae
            + self.time
            + self.ruin
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "reward_base": self.base,
            "reward_turnover": self.turnover,
            "reward_drawdown": self.drawdown,
            "reward_tail": self.tail,
            "reward_mae": self.mae,
            "reward_time": self.time,
            "reward_ruin": self.ruin,
        }
