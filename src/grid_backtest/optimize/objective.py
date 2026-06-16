"""目标函数：单指标 + 复合加权得分。

``Objective.score(trial_metrics, normalizers)`` 是纯函数式打分，
由 ``Optimizer`` 在收集完所有 trial 之后一次性传入 min/max refs 完成归一化。
这样每组 trial 互不依赖，便于 ``joblib`` 并行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import math


# 复合得分默认权重 —— 与用户确认：sharpe 主，return 次之，max_dd 兜底。
DEFAULT_WEIGHTS: dict[str, float] = {
    "sharpe": 0.5,
    "total_return": 0.3,
    "max_drawdown": 0.2,  # 注意：用的是原始回撤（负数），加权时也按值
}


@dataclass
class Normalizers:
    """一组 trial 上的 min/max，用于把不同指标线性映射到 [0, 1]。

    区间为 0（即 max == min）时返回 0.5，避免 ``ZeroDivisionError``。
    """

    mins: dict[str, float]
    maxs: dict[str, float]

    def normalize(self, key: str, value: float) -> float:
        lo, hi = self.mins.get(key, value), self.maxs.get(key, value)
        if hi == lo:
            return 0.5
        return (value - lo) / (hi - lo)


@dataclass
class Objective:
    """计算单个 trial 的最终得分。

    复合得分形式：``sum(weights[k] * normalize(k, raw_value))``；
    单指标形式：直接返回该指标原始值。

    Parameters
    ----------
    metric : "composite" | "sharpe" | "total_return" | "annualized_return" | "max_drawdown" | "win_rate"
        优化目标；``composite`` 走加权得分。
    weights : dict | None
        composite 模式下的权重，缺省时用 ``DEFAULT_WEIGHTS``。
    min_trades : int
        成交笔数低于该值视为噪声，强制返回 ``-inf``。
    """

    metric: str = "composite"
    weights: dict[str, float] | None = None
    min_trades: int = 5

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = dict(DEFAULT_WEIGHTS)
        if self.metric not in (
            "composite",
            "sharpe",
            "total_return",
            "annualized_return",
            "max_drawdown",
            "win_rate",
        ):
            raise ValueError(f"不支持的 metric: {self.metric}")

    # ---- 公开接口 ----

    def score(self, raw: dict[str, float], norm: Normalizers | None = None) -> float:
        """对一次 trial 的指标字典打分。

        Parameters
        ----------
        raw
            ``BacktestResult.summary()`` 风格的字典（含 n_trades 等）。
        norm
            composite 模式必需；用于跨 trial 归一化。
        """
        if int(raw.get("n_trades", 0)) < self.min_trades:
            return -math.inf

        if self.metric != "composite":
            v = raw.get(self.metric)
            return float(v) if v is not None else -math.inf

        # composite
        if norm is None:
            raise ValueError("composite 模式必须传入 Normalizers")
        s = 0.0
        for k, w in self.weights.items():
            v = raw.get(k)
            if v is None:
                continue
            s += w * norm.normalize(k, float(v))
        return s

    def explain(self) -> str:
        """人类可读的当前目标描述，便于日志。"""
        if self.metric == "composite":
            parts = ", ".join(f"{k}={w:g}" for k, w in self.weights.items())
            return f"composite[{parts}]"
        return f"{self.metric}"


__all__ = ["Objective", "Normalizers", "DEFAULT_WEIGHTS"]
