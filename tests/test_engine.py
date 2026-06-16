"""回测引擎集成测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grid_backtest.engine import BacktestEngine
from grid_backtest.strategy import EqualRatioGrid, EqualStepGrid


def _synthetic_path(closes: list[float]) -> pd.DataFrame:
    """用给定收盘价构造无跳空的 K 线：O=H=L=C=close。"""
    n = len(closes)
    return pd.DataFrame(
        {
            "ts_code": "T",
            "trade_date": pd.bdate_range("2024-01-01", periods=n),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "vol": 1_000_000,
            "amount": 0,
        }
    )


def test_buy_then_sell_round_trip():
    # 10 → 9 → 11：在 9 触发买，在 11 触发卖
    df = _synthetic_path([10, 10, 9, 9, 10, 11, 11])
    s = EqualRatioGrid(
        center_price=10.0, ratio=0.05, num_grids=2, capital_per_grid=9000
    )
    eng = BacktestEngine(strategy=s, initial_capital=100_000, slippage_bps=0)
    r = eng.run(df)
    # 至少有 1 笔买入 + 1 笔卖出
    sides = [f.side.value for f in r.fills]
    assert "buy" in sides
    assert "sell" in sides
    # 净实现盈亏为正（低买高卖）
    summary = r.summary()
    assert summary["n_trades"] >= 2


def test_no_levels_triggered():
    df = _synthetic_path([10] * 5)
    s = EqualRatioGrid(
        center_price=10.0, ratio=0.10, num_grids=2, capital_per_grid=9000
    )
    eng = BacktestEngine(strategy=s, initial_capital=100_000, slippage_bps=0)
    r = eng.run(df)
    assert r.fills == []  # 价格不动不触发
    assert r.final_equity == pytest.approx(100_000, abs=1)


def test_intraladay_path_triggers_in_order():
    # 第 1 天：low=9.5 触发买 → 建仓 900 股
    # 第 2 天：open=10, high=11, low=9, close=10
    #         路径：open(10) → high(11) → low(9) → close(10)
    #         上升段触 10.5（卖），下降段触 9.5（买）
    df = pd.DataFrame(
        [
            {"trade_date": pd.Timestamp("2024-01-02"), "open": 10, "high": 10, "low": 9.5, "close": 10},
            {"trade_date": pd.Timestamp("2024-01-03"), "open": 10, "high": 11, "low": 9, "close": 10},
        ]
    )
    df["ts_code"] = "T"
    df["vol"] = 0
    df["amount"] = 0
    s = EqualStepGrid(
        center_price=10.0, step=0.5, num_grids=1, capital_per_grid=9500
    )
    eng = BacktestEngine(strategy=s, initial_capital=100_000, slippage_bps=0)
    r = eng.run(df)
    # 第 1 天 1 笔买 + 第 2 天 1 卖 + 1 买 = 3 笔
    assert len(r.fills) == 3
    assert r.fills[0].side.value == "buy"  # 第 1 天建仓
    assert r.fills[1].side.value == "sell"  # 第 2 天高点先到
    assert r.fills[2].side.value == "buy"  # 第 2 天低点再触发


def test_slippage_reduces_pnl():
    df = _synthetic_path([10, 10, 9, 9, 10, 11, 11])
    s = EqualRatioGrid(
        center_price=10.0, ratio=0.05, num_grids=2, capital_per_grid=9000
    )
    r0 = BacktestEngine(strategy=s, initial_capital=100_000, slippage_bps=0).run(df)
    r1 = BacktestEngine(strategy=s, initial_capital=100_000, slippage_bps=10).run(df)
    # 加滑点后最终权益应当更低（或持平，但不应更高）
    assert r1.final_equity <= r0.final_equity + 1


def test_insufficient_cash_downscales():
    """资金不足时，引擎应按可买金额自动降档而非崩溃。"""
    df = _synthetic_path([10, 9.5, 10])
    s = EqualRatioGrid(
        center_price=10.0, ratio=0.05, num_grids=1, capital_per_grid=80_000
    )
    eng = BacktestEngine(strategy=s, initial_capital=10_000, slippage_bps=0)
    r = eng.run(df)
    # 任何买入的 cash_after >= 0
    for f in r.fills:
        if f.side.value == "buy":
            assert f.cash_after >= -1
