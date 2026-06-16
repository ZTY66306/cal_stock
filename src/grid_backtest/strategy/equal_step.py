"""等额/等差网格：相邻档位按固定价差分布。"""

from __future__ import annotations

from dataclasses import dataclass

from .base import GridContext, GridLevel, StaticGridStrategy


@dataclass
class EqualStepGrid(StaticGridStrategy):
    """等差网格（算术步长）。

    Parameters
    ----------
    center_price : float
        中心价。
    step : float
        价差，如 0.50 表示相邻档差 0.5 元。
    num_grids : int
        上下各挂的档数。
    capital_per_grid : float
        每档分配的资金。
    lot : int
        最小交易单位。
    """

    center_price: float
    step: float = 0.5
    num_grids: int = 10
    capital_per_grid: float = 10_000.0
    lot: int = 100

    name: str = "equal_step"

    def _compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        if self.center_price <= 0 or self.step <= 0 or self.num_grids <= 0:
            return []

        shares = self.amount_to_shares(self.capital_per_grid, self.center_price, self.lot)
        if shares <= 0:
            return []

        levels: list[GridLevel] = []
        for k in range(1, self.num_grids + 1):
            buy_price = round(self.center_price - self.step * k, 2)
            sell_price = round(self.center_price + self.step * k, 2)
            if buy_price > 0:
                levels.append(GridLevel(price=buy_price, qty=shares))
            levels.append(GridLevel(price=sell_price, qty=-shares))
        return sorted(levels, key=lambda lv: lv.price)
