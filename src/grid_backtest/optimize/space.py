"""参数搜索空间定义。

每个网格策略对应一个工厂函数，返回一个 ``Param`` 列表。
``STRATEGY_SPACES`` 把 CLI 上的策略名映射到对应工厂。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

ParamKind = Literal["float", "int", "choice"]


@dataclass(frozen=True)
class Param:
    """单个可优化参数的定义。

    Attributes
    ----------
    name : str
        必须与策略构造函数的字段名一致（如 ``ratio``、``num_grids``）。
    kind : "float" | "int" | "choice"
        ``choice`` 时取 ``choices``；其余取 ``low / high``，网格采样额外用 ``step``。
    low, high : float | int | None
        取值范围（含端点）。
    step : float | int | None
        网格采样步长；为 ``None`` 时随机采样器自动决定。
    choices : tuple
        ``kind == "choice"`` 时的可选值。
    """

    name: str
    kind: ParamKind
    low: float | int | None = None
    high: float | int | None = None
    step: float | int | None = None
    choices: tuple = ()

    def values_grid(self) -> list:
        """返回该参数在网格模式下的所有取值。"""
        if self.kind == "choice":
            return list(self.choices)
        if self.low is None or self.high is None or self.step is None:
            raise ValueError(f"参数 {self.name} 缺少 low/high/step")
        if self.kind == "int":
            return list(range(int(self.low), int(self.high) + 1, int(self.step)))
        # float：用 round 抑制浮点漂移
        n = int(round((self.high - self.low) / self.step)) + 1
        return [round(self.low + i * self.step, 10) for i in range(n)]


def equal_ratio_space() -> list[Param]:
    return [
        Param("ratio", "float", 0.01, 0.10, 0.01),
        Param("num_grids", "int", 3, 10, 1),
        Param("capital_per_grid", "float", 5_000, 20_000, 5_000),
    ]


def equal_step_space() -> list[Param]:
    return [
        Param("step", "float", 0.10, 1.00, 0.10),
        Param("num_grids", "int", 3, 10, 1),
        Param("capital_per_grid", "float", 5_000, 20_000, 5_000),
    ]


def dynamic_space() -> list[Param]:
    return [
        Param("method", "choice", choices=("atr", "boll")),
        Param("lookback", "int", 10, 30, 5),
        Param("atr_mult", "float", 1.0, 3.0, 0.5),
        Param("num_grids", "int", 3, 8, 1),
        Param("capital_per_grid", "float", 5_000, 15_000, 5_000),
    ]


def breakout_space() -> list[Param]:
    return [
        Param("ratio", "float", 0.01, 0.10, 0.01),
        Param("num_grids", "int", 3, 8, 1),
        Param("capital_per_grid", "float", 5_000, 15_000, 5_000),
        Param("break_outside", "int", 1, 4, 1),
    ]


# CLI 策略名 → 搜索空间工厂
STRATEGY_SPACES: dict[str, Callable[[], list[Param]]] = {
    "equal_ratio": equal_ratio_space,
    "equal_step": equal_step_space,
    "dynamic": dynamic_space,
    "breakout": breakout_space,
}


__all__ = [
    "Param",
    "equal_ratio_space",
    "equal_step_space",
    "dynamic_space",
    "breakout_space",
    "STRATEGY_SPACES",
]
