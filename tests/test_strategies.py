"""策略层单元测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from grid_backtest.strategy import (
    BreakMode,
    BreakoutGrid,
    DynamicGrid,
    EqualRatioGrid,
    EqualStepGrid,
)
from grid_backtest.strategy.base import GridContext, OrderSide


def _ctx(close=10.0, n=30):
    dates = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame(
        {
            "ts_code": "X",
            "trade_date": dates,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "vol": 0,
            "amount": 0,
        }
    )
    return GridContext(
        initial_capital=100_000,
        cash=100_000,
        position=0,
        avg_cost=0,
        bar=df.iloc[-1],
        history=df,
    )


def test_equal_ratio_levels():
    s = EqualRatioGrid(center_price=10.0, ratio=0.05, num_grids=3, capital_per_grid=10_000)
    levels = s.compute_levels(_ctx())
    prices = [lv.price for lv in levels]
    assert len(prices) == 6  # 3 buy + 3 sell
    # 价格应严格按升序排列
    assert prices == sorted(prices)
    # 中心价之下都是 buy
    below = [lv for lv in levels if lv.price < 10.0]
    assert all(lv.qty > 0 for lv in below)
    # 中心价之上都是 sell
    above = [lv for lv in levels if lv.price > 10.0]
    assert all(lv.qty < 0 for lv in above)


def test_equal_step_levels():
    s = EqualStepGrid(center_price=10.0, step=0.5, num_grids=3, capital_per_grid=10_000)
    levels = s.compute_levels(_ctx())
    prices = [lv.price for lv in levels]
    assert prices == sorted(prices)
    # 中心价被排除 → 上下各 3 档；每侧相邻差 0.5
    below = [p for p in prices if p < 10.0]
    above = [p for p in prices if p > 10.0]
    assert len(below) == 3 and len(above) == 3
    for grp in (below, above):
        diffs = [round(b - a, 2) for a, b in zip(grp, grp[1:])]
        assert all(d == 0.5 for d in diffs)


def test_dynamic_levels_change_with_history():
    s = DynamicGrid(method="atr", lookback=10, num_grids=3, capital_per_grid=10_000, center_ma=5)
    ctx1 = _ctx(close=10.0, n=30)
    lv1 = s.compute_levels(ctx1)

    # 构造一个价格更高的历史 → 网格应整体上移
    dates = pd.bdate_range("2024-02-20", periods=30)
    df2 = pd.DataFrame(
        {
            "ts_code": "X",
            "trade_date": dates,
            "open": 20.0,
            "high": 20.5,
            "low": 19.5,
            "close": 20.0,
            "vol": 0,
            "amount": 0,
        }
    )
    ctx2 = GridContext(
        initial_capital=100_000,
        cash=100_000,
        position=0,
        avg_cost=0,
        bar=df2.iloc[-1],
        history=df2,
    )
    s2 = DynamicGrid(method="atr", lookback=10, num_grids=3, capital_per_grid=10_000, center_ma=5)
    lv2 = s2.compute_levels(ctx2)
    assert min(lv2) > min(lv1)
    assert max(lv2) > max(lv1)


def test_breakout_marks_outside_levels():
    s = BreakoutGrid(
        center_price=10.0,
        ratio=0.05,
        num_grids=3,
        capital_per_grid=10_000,
        break_outside=2,
        on_break=BreakMode.STOP,
    )
    levels = s.compute_levels(_ctx())
    # 上下沿两个标记档 (qty=0)
    markers = [lv for lv in levels if lv.qty == 0]
    assert len(markers) == 2
    # 内部档仍是带方向的
    directed = [lv for lv in levels if lv.qty != 0]
    assert any(lv.qty > 0 for lv in directed) and any(lv.qty < 0 for lv in directed)


def test_equal_ratio_invalid_params_return_empty():
    s = EqualRatioGrid(center_price=0, ratio=0.05, num_grids=3, capital_per_grid=10_000)
    assert s.compute_levels(_ctx()) == []
    s2 = EqualRatioGrid(center_price=10, ratio=0, num_grids=3, capital_per_grid=10_000)
    assert s2.compute_levels(_ctx()) == []
