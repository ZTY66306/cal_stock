"""策略抽象基类与公共类型定义。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from ..engine import PortfolioState


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"


@dataclass(frozen=True)
class Order:
    """单次下单意图。引擎负责撮合、滑点与手续费。"""

    side: OrderSide
    price: float  # 触发价（限价）
    qty: int  # 股数；A 股按 100 的整数倍


@dataclass
class GridContext:
    """策略在每次重新计算网格时可读到的当前组合状态。"""

    initial_capital: float
    cash: float
    position: int  # 持仓股数
    avg_cost: float  # 持仓均价
    bar: pd.Series  # 当前 K 线（最近一根）
    history: pd.DataFrame  # 截至当前 bar 的历史（含当前 bar）


@dataclass(frozen=True)
class GridLevel:
    """一个网格档位。qty 为正=买入、负=卖出。"""

    price: float
    qty: int

    def __lt__(self, other: "GridLevel") -> bool:
        # 让 min/max/list.sort 等默认按价位排序，便于排错与测试
        return self.price < other.price


class GridStrategy(ABC):
    """网格策略抽象基类。

    核心约定：策略在每个 bar 上重新计算自己的网格档位（buy/sell/价格/数量），
    引擎按 OHLC 关键点遍历撮合。
    """

    name: str = "base"

    @abstractmethod
    def compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        """根据当前历史/账户状态返回一组网格档位。"""

    # ---- 工具：金额→股数（A 股 100 股一手） ----

    @staticmethod
    def amount_to_shares(amount: float, price: float, lot: int = 100) -> int:
        """把目标金额换算成可交易的整手股数。"""
        if price <= 0:
            return 0
        raw = int(amount // price)
        return max(raw - (raw % lot), 0)


class StaticGridStrategy(GridStrategy):
    """网格档位在生命周期内不变：策略类只返回一次即可，引擎不会重算。

    简单策略继承这个基类可避免每个 bar 重复算同一组价格。
    """

    _cached: list[GridLevel] | None = None
    _cached_for: tuple | None = None

    def compute_levels(self, ctx: GridContext) -> list[GridLevel]:
        key = (id(ctx.history), ctx.bar.name)
        if self._cached_for == key and self._cached is not None:
            return self._cached
        levels = self._compute_levels(ctx)
        self._cached = levels
        self._cached_for = key
        return levels

    @abstractmethod
    def _compute_levels(self, ctx: GridContext) -> list[GridLevel]: ...
