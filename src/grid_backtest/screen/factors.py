"""技术因子定义与计算。

每个 ``Factor`` 是一个 ``(name, fn, higher_is_better)`` 三元组；
``fn`` 接受一个含 OHLCV 的日 K DataFrame，返回单个 float。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Factor:
    name: str
    fn: Callable[[pd.DataFrame], float]
    higher_is_better: bool = True


# ---------- 各因子的实现 ----------


def momentum_N(df: pd.DataFrame, n: int = 20) -> float:
    """``(close[-1] / close[-N] - 1)``；要求至少有 N+1 行。"""
    if len(df) < n + 1:
        return float("nan")
    c = df["close"].astype(float).iloc[-(n + 1) :]
    if c.iloc[0] <= 0:
        return float("nan")
    return float(c.iloc[-1] / c.iloc[0] - 1.0)


def ma_cross(df: pd.DataFrame, window: int = 20) -> float:
    """``close[-1] / MA(window) - 1``；正数=站上均线。"""
    if len(df) < window:
        return float("nan")
    c = df["close"].astype(float)
    ma = c.rolling(window, min_periods=window).mean().iloc[-1]
    if pd.isna(ma) or ma <= 0:
        return float("nan")
    return float(c.iloc[-1] / ma - 1.0)


def volatility_N(df: pd.DataFrame, n: int = 20) -> float:
    """最近 N 日对数收益的标准差（年化前）。"""
    if len(df) < n + 1:
        return float("nan")
    c = df["close"].astype(float).iloc[-(n + 1) :]
    rets = np.log(c).diff().dropna()
    if len(rets) < 2:
        return float("nan")
    return float(rets.std(ddof=0))


def max_drawdown_N(df: pd.DataFrame, n: int = 60) -> float:
    """最近 N 日收盘价序列的最大回撤（负数，越小越差）。"""
    if len(df) < 2:
        return float("nan")
    c = df["close"].astype(float).iloc[-n:]
    peak = c.cummax()
    dd = c / peak - 1.0
    return float(dd.min())


def avg_amount_N(df: pd.DataFrame, n: int = 20) -> float:
    """最近 N 日成交额均值（万元→元）；流动性代理变量。"""
    if len(df) < n:
        return float("nan")
    a = df["amount"].astype(float).iloc[-n:]
    return float(a.mean())


# ---------- 默认因子集 ----------


def _momentum_20d(df: pd.DataFrame) -> float:
    return momentum_N(df, 20)


def _ma_cross_20(df: pd.DataFrame) -> float:
    return ma_cross(df, 20)


def _volatility_20d(df: pd.DataFrame) -> float:
    return volatility_N(df, 20)


def _max_drawdown_60d(df: pd.DataFrame) -> float:
    return max_drawdown_N(df, 60)


def _avg_amount_20d(df: pd.DataFrame) -> float:
    return avg_amount_N(df, 20)


DEFAULT_FACTORS: list[Factor] = [
    Factor(name="momentum_20d", fn=_momentum_20d, higher_is_better=True),
    Factor(name="ma_cross_20", fn=_ma_cross_20, higher_is_better=True),
    Factor(name="volatility_20d", fn=_volatility_20d, higher_is_better=False),
    Factor(name="max_drawdown_60d", fn=_max_drawdown_60d, higher_is_better=False),
    Factor(name="avg_amount_20d", fn=_avg_amount_20d, higher_is_better=True),
]


def compute_factors(
    df: pd.DataFrame, factors: list[Factor] | None = None
) -> dict[str, float]:
    """对单只股票的日 K 计算全部因子；返回 ``{factor_name: value}``。"""
    factors = factors or DEFAULT_FACTORS
    return {f.name: float(f.fn(df)) for f in factors}


__all__ = [
    "Factor",
    "momentum_N",
    "ma_cross",
    "volatility_N",
    "max_drawdown_N",
    "avg_amount_N",
    "DEFAULT_FACTORS",
    "compute_factors",
]