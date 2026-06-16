"""业绩指标测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from grid_backtest.engine import BacktestResult, Fill
from grid_backtest.strategy.base import OrderSide


def _mk_result(equity_curve, fills=None) -> BacktestResult:
    daily = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=len(equity_curve)),
            "close": 10.0,
            "cash": equity_curve,
            "position": 0,
            "equity": equity_curve,
        }
    )
    return BacktestResult(
        fills=fills or [],
        daily=daily,
        initial_capital=equity_curve[0],
        final_equity=equity_curve[-1],
    )


def test_metrics_basic_uptrend():
    curve = [100_000, 101_000, 102_500, 104_000, 105_500]
    r = _mk_result(curve)
    m = r.summary()
    assert m["total_return"] > 0
    assert m["annualized_return"] > 0
    assert m["max_drawdown"] == 0.0  # 单调上行无回撤
    assert m["sharpe"] > 0


def test_metrics_drawdown():
    curve = [100_000, 110_000, 99_000, 105_000]
    r = _mk_result(curve)
    m = r.summary()
    # 峰值 110k，谷值 99k → 回撤约 10%
    assert -0.11 < m["max_drawdown"] < -0.09


def test_win_rate():
    fills = [
        Fill(date=pd.Timestamp("2024-01-02"), side=OrderSide.BUY, price=10, qty=100, fee=1, slippage=0, cash_after=0, position_after=100),
        Fill(date=pd.Timestamp("2024-01-03"), side=OrderSide.SELL, price=11, qty=100, fee=1, slippage=0, cash_after=1100, position_after=0),
        Fill(date=pd.Timestamp("2024-01-04"), side=OrderSide.BUY, price=12, qty=100, fee=1, slippage=0, cash_after=0, position_after=100),
        Fill(date=pd.Timestamp("2024-01-05"), side=OrderSide.SELL, price=11, qty=100, fee=1, slippage=0, cash_after=1100, position_after=0),
    ]
    r = _mk_result([100_000, 100_000, 100_000, 100_000], fills)
    m = r.summary()
    assert m["n_trades"] == 4
    assert 0.0 < m["win_rate"] < 1.0
