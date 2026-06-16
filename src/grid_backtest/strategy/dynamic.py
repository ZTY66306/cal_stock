"""动态网格：中心价与宽度随波动率自适应。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .base import GridContext, GridLevel, GridStrategy


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """经典 ATR：TR = max(H-L, |H-prevC|, |L-prevC|) 的 N 日均值。"""
    prev_c = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


@dataclass
class DynamicGrid(GridStrategy):
    """动态网格。

    中心价 = 最近 close 的移动平均；半宽 = k * ATR（或 k * 布林带宽度）。
    按需每隔 ``recompute_every`` 根 bar 重新计算一次。

    Parameters
    ----------
    method : "atr" | "boll"
        波动率度量方式。
    lookback : int
        计算中心价与波动率的回看窗口。
    atr_mult / band_mult : float
        半宽 = 波动率 * 倍数。
    num_grids : int
        上下档数。
    capital_per_grid : float
        每档分配的资金。
    center_ma : int
        中心价用 MA 的周期。
    recompute_every : int
        每多少根 bar 重新计算一次网格（默认 1 = 每个 bar）。
    lot : int
        最小交易单位。
    """

    method: Literal["atr", "boll"] = "atr"
    lookback: int = 20
    atr_mult: float = 2.0
    band_mult: float = 2.0
    num_grids: int = 8
    capital_per_grid: float = 10_000.0
    center_ma: int = 20
    recompute_every: int = 1
    lot: int = 100

    name: str = "dynamic"

    _last_recompute_idx: int = -1
    _cached_levels: list[GridLevel] = field(default_factory=list)

    def compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        idx = len(ctx.history) - 1
        if (
            self._cached_levels
            and idx - self._last_recompute_idx < self.recompute_every
        ):
            return self._cached_levels

        hist = ctx.history
        if len(hist) < max(self.lookback, self.center_ma) + 1:
            return self._cached_levels  # 样本不足，维持上一版

        close = hist["close"].astype(float)
        high = hist["high"].astype(float)
        low = hist["low"].astype(float)

        center = float(close.rolling(self.center_ma, min_periods=1).mean().iloc[-1])
        if center <= 0:
            return self._cached_levels

        if self.method == "atr":
            vol = float(_atr(high, low, close, self.lookback).iloc[-1])
            half_width = self.atr_mult * vol
        else:  # boll
            ma = close.rolling(self.lookback, min_periods=1).mean()
            sd = close.rolling(self.lookback, min_periods=1).std().fillna(0.0)
            half_width = self.band_mult * float(sd.iloc[-1])
        if half_width <= 0:
            return self._cached_levels

        # 把半宽均匀切 num_grids 份，得到等差步长
        step = half_width / self.num_grids
        shares = self.amount_to_shares(self.capital_per_grid, center, self.lot)
        if shares <= 0:
            return self._cached_levels

        levels: list[GridLevel] = []
        for k in range(1, self.num_grids + 1):
            buy_p = round(center - step * k, 2)
            sell_p = round(center + step * k, 2)
            if buy_p > 0:
                levels.append(GridLevel(price=buy_p, qty=shares))
            levels.append(GridLevel(price=sell_p, qty=-shares))

        self._cached_levels = sorted(levels, key=lambda lv: lv.price)
        self._last_recompute_idx = idx
        return self._cached_levels
