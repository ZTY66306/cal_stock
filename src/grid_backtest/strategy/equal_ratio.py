"""等比网格：相邻档位按固定比例分布。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import GridContext, GridLevel, StaticGridStrategy


@dataclass
class EqualRatioGrid(StaticGridStrategy):
    """等比网格（几何步长）。

    Parameters
    ----------
    center_price : float
        中心价；通常取回测区间首日的收盘价。
    ratio : float
        相邻档位的乘数，如 0.03 表示 3%。
    num_grids : int
        上下各挂的档数（不含中心）。
    capital_per_grid : float
        每档分配的资金；按此金额与中心价换算成整手股数。
    lot : int
        最小交易单位（A 股 100）。
    """

    center_price: float
    ratio: float = 0.03
    num_grids: int = 10
    capital_per_grid: float = 10_000.0
    lot: int = 100

    name: str = "equal_ratio"

    def _compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        if self.center_price <= 0 or self.ratio <= 0 or self.num_grids <= 0:
            return []

        shares = self.amount_to_shares(self.capital_per_grid, self.center_price, self.lot)
        if shares <= 0:
            return []

        levels: list[GridLevel] = []
        # 中心价之下：买入档
        for k in range(1, self.num_grids + 1):
            price = round(self.center_price * (1 - self.ratio) ** k, 2)
            if price <= 0:
                continue
            levels.append(GridLevel(price=price, qty=shares))
        # 中心价之上：卖出档
        for k in range(1, self.num_grids + 1):
            price = round(self.center_price * (1 + self.ratio) ** k, 2)
            levels.append(GridLevel(price=price, qty=-shares))
        return sorted(levels, key=lambda lv: lv.price)
