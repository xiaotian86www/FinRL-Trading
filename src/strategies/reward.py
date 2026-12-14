"""Reward configuration for the BTC position environment.

R0 is the original objective: scaling * log1p(net return).  R1 adds two optional
penalties that target path risk instead of only the per-bar mean:

- drawdown_penalty * increase_in_drawdown
- tail_penalty * shortfall_below_recent_quantile

Both penalties are charged only after the transition that caused them, so the
reward remains causal.  They are deliberately off by default; ablations should
change one coefficient at a time.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    """Immutable reward coefficients shared by training and evaluation."""

    scaling: float = 10.0
    drawdown_penalty: float = 0.0
    tail_penalty: float = 0.0
    tail_quantile: float = 0.05
    tail_window: int = 500
    net_clip: float = 0.5

    def __post_init__(self) -> None:
        for name in ("scaling", "drawdown_penalty", "tail_penalty"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.scaling <= 0.0:
            raise ValueError("scaling must be positive")
        if not 0.0 < float(self.tail_quantile) < 0.5:
            raise ValueError("tail_quantile must be in (0, 0.5)")
        if int(self.tail_window) < 20:
            raise ValueError("tail_window must be >= 20")
        if not 0.0 < float(self.net_clip) < 1.0:
            raise ValueError("net_clip must be in (0, 1)")

    @property
    def is_shaped(self) -> bool:
        return self.drawdown_penalty > 0.0 or self.tail_penalty > 0.0
