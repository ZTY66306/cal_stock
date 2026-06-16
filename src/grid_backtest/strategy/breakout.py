"""条件单/突破网格：突破外沿后停止开仓或反向。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import pandas as pd

from .base import GridContext, GridLevel, GridStrategy


class BreakMode(str, Enum):
    STOP = "stop"  # 突破后停止交易
    REVERSE = "reverse"  # 突破后反向开仓（清掉当前方向并开反向）
    FOLLOW = "follow"  # 突破后顺势追仓（突破上加仓）


@dataclass
class BreakoutGrid(GridStrategy):
    """突破型网格。

    在等比/等差网格的基础上，额外设定一个「外沿」。当价格突破外沿时按
    ``on_break`` 模式响应：

    * stop    —— 全部清仓并停止开新仓
    * reverse —— 全部清仓并开反向仓位
    * follow  —— 在突破价位顺势加倍开仓

    Parameters
    ----------
    center_price : float
    ratio : float
    num_grids : int
    capital_per_grid : float
    break_outside : int
        外沿距离（中心价 ± ratio*break_outside）。
    on_break : BreakMode
    lot : int
    """

    center_price: float
    ratio: float = 0.03
    num_grids: int = 10
    capital_per_grid: float = 10_000.0
    break_outside: int = 2
    on_break: BreakMode = BreakMode.STOP
    lot: int = 100

    name: str = "breakout"

    _trading_enabled: bool = field(default=True)

    def _inner_levels(self, ctx: GridContext) -> list[GridLevel]:
        if self.center_price <= 0 or self.ratio <= 0 or self.num_grids <= 0:
            return []
        shares = self.amount_to_shares(self.capital_per_grid, self.center_price, self.lot)
        if shares <= 0:
            return []
        levels: list[GridLevel] = []
        for k in range(1, self.num_grids + 1):
            buy_p = round(self.center_price * (1 - self.ratio) ** k, 2)
            sell_p = round(self.center_price * (1 + self.ratio) ** k, 2)
            if buy_p > 0:
                levels.append(GridLevel(price=buy_p, qty=shares))
            levels.append(GridLevel(price=sell_p, qty=-shares))
        return sorted(levels, key=lambda lv: lv.price)

    def compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        if not self._trading_enabled:
            return []

        levels = self._inner_levels(ctx)
        # 外沿价位用于引擎识别突破（价位 = 0 表示无效档）
        upper = round(self.center_price * (1 + self.ratio) ** (self.num_grids + self.break_outside), 2)
        lower = round(self.center_price * (1 - self.ratio) ** (self.num_grids + self.break_outside), 2)
        # 突破档不参与常规撮合，用特殊 qty 标识
        levels.append(GridLevel(price=upper, qty=0))  # 标记为突破上沿
        levels.append(GridLevel(price=lower, qty=0))  # 标记为突破下沿
        return sorted(levels, key=lambda lv: lv.price)

    # ---- 引擎回调：告知是否突破 ----

    def on_break(self, side: Literal["up", "down"]) -> BreakMode:
        """价格突破外沿时由引擎调用；返回本策略的应对模式。"""
        return self.on_break

    def on_break_executed(self, side: Literal["up", "down"]) -> None:
        """引擎完成突破单后回调，用于更新 ``_trading_enabled``。"""
        if self.on_break == BreakMode.STOP:
            self._trading_enabled = False
        # reverse / follow 保留交易权限
