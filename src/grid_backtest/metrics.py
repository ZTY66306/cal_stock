"""回测业绩指标。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult


def compute_metrics(result: "BacktestResult") -> dict[str, float]:
    daily: pd.DataFrame = result.daily
    if daily.empty:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "n_trades": 0,
            "avg_pnl_per_trade": 0.0,
        }

    equity = daily["equity"].astype(float)
    init = float(result.initial_capital) or float(equity.iloc[0])
    final = float(equity.iloc[-1])
    total_return = final / init - 1.0

    n_days = max(len(equity) - 1, 1)
    annualized = (1 + total_return) ** (252 / n_days) - 1 if total_return > -1 else -1.0

    # 最大回撤
    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min())

    # 日收益 → 夏普
    daily_ret = equity.pct_change().fillna(0.0)
    if daily_ret.std(ddof=0) > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std(ddof=0) * math.sqrt(252))
    else:
        sharpe = 0.0

    # 成交级胜率：相邻两笔同标的买卖配对计算
    fills = result.fills
    n_trades = len(fills)
    win_rate, avg_pnl = _trade_pnl(fills)

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized),
        "max_drawdown": float(max_dd),
        "sharpe": float(sharpe),
        "win_rate": float(win_rate),
        "n_trades": int(n_trades),
        "avg_pnl_per_trade": float(avg_pnl),
    }


def _trade_pnl(fills) -> tuple[float, float]:
    """配对买卖计算已实现盈亏。

    这里采用「平均成本法」：先买后卖时，每笔卖出按当时平均成本计算盈亏。
    适合网格这种高频小笔同向交易的场景。
    """
    if not fills:
        return 0.0, 0.0
    pos = 0
    cost = 0.0
    pnls: list[float] = []
    for f in fills:
        if f.side.value == "buy":
            cost = (cost * pos + f.price * f.qty) / (pos + f.qty) if pos + f.qty > 0 else 0.0
            pos += f.qty
        else:
            qty = min(f.qty, pos)
            if qty <= 0:
                continue
            pnl = (f.price - cost) * qty - f.fee
            pnls.append(pnl)
            pos -= qty
            if pos == 0:
                cost = 0.0
    if not pnls:
        return 0.0, 0.0
    wins = sum(1 for p in pnls if p > 0)
    return wins / len(pnls), float(np.mean(pnls))
