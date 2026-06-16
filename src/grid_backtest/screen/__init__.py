"""选股 (Screener)：从全 A 股票池按技术因子 / 网格策略回测得分筛选候选。"""

from .universe import Universe
from .factors import (
    Factor,
    momentum_N,
    ma_cross,
    volatility_N,
    max_drawdown_N,
    avg_amount_N,
    DEFAULT_FACTORS,
)
from .screener import Screener, ScreenResult

__all__ = [
    "Universe",
    "Factor",
    "momentum_N",
    "ma_cross",
    "volatility_N",
    "max_drawdown_N",
    "avg_amount_N",
    "DEFAULT_FACTORS",
    "Screener",
    "ScreenResult",
]