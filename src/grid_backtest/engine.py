"""日 K 粒度的网格回测引擎。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

from .strategy.base import (
    GridContext,
    GridLevel,
    GridStrategy,
    OrderSide,
)


@dataclass
class PortfolioState:
    cash: float
    position: int = 0
    avg_cost: float = 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.position * price


@dataclass
class Fill:
    date: pd.Timestamp
    side: OrderSide
    price: float  # 含滑点的实际成交价
    qty: int
    fee: float  # 佣金+印花税
    slippage: float  # 滑点金额
    cash_after: float
    position_after: int
    reason: str = ""  # 来自哪一档网格（buy/sell/break 等）


@dataclass
class BacktestResult:
    fills: list[Fill] = field(default_factory=list)
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    initial_capital: float = 0.0
    final_equity: float = 0.0

    def summary(self) -> dict[str, float]:
        from .metrics import compute_metrics

        m = compute_metrics(self)
        return m

    def trades_df(self) -> pd.DataFrame:
        if not self.fills:
            return pd.DataFrame()
        return pd.DataFrame([f.__dict__ for f in self.fills])


class BacktestEngine:
    """日 K 网格回测引擎。

    Parameters
    ----------
    strategy : GridStrategy
    initial_capital : float
    commission_rate : float
        佣金费率（双边），默认万 2.5。
    stamp_tax : float
        印花税率（仅卖出），默认万 5。
    min_commission : float
        最低佣金（元），默认 5。
    slippage_bps : float
        滑点（bp），默认 1。
    lot : int
        最小交易单位。
    """

    def __init__(
        self,
        strategy: GridStrategy,
        initial_capital: float = 100_000.0,
        commission_rate: float = 0.00025,
        stamp_tax: float = 0.0005,
        min_commission: float = 5.0,
        slippage_bps: float = 1.0,
        lot: int = 100,
    ) -> None:
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_tax = stamp_tax
        self.min_commission = min_commission
        self.slippage_bps = slippage_bps
        self.lot = lot

    # ---- 主流程 ----

    def run(self, df: pd.DataFrame) -> BacktestResult:
        if df.empty:
            raise ValueError("输入行情为空")
        if not {"open", "high", "low", "close"}.issubset(df.columns):
            raise ValueError("df 至少需要 open/high/low/close 列")

        df = df.reset_index(drop=True).copy()
        state = PortfolioState(cash=self.initial_capital)
        fills: list[Fill] = []
        daily_records: list[dict] = []

        for i, bar in df.iterrows():
            prev_close = float(df.iloc[i - 1]["close"]) if i > 0 else float(bar["open"])
            history = df.iloc[: i + 1].copy()
            history.attrs["name"] = bar.name

            ctx = GridContext(
                initial_capital=self.initial_capital,
                cash=state.cash,
                position=state.position,
                avg_cost=state.avg_cost,
                bar=bar,
                history=history,
            )
            levels = self.strategy.compute_levels(ctx)
            touch_seq = self._traverse(prev_close, bar, levels)

            for lv, side in touch_seq:
                fill = self._execute(lv, side, bar["trade_date"], state, reason="grid")
                if fill is not None:
                    fills.append(fill)

            equity = state.equity(float(bar["close"]))
            daily_records.append(
                {
                    "date": bar["trade_date"],
                    "close": float(bar["close"]),
                    "cash": state.cash,
                    "position": state.position,
                    "equity": equity,
                }
            )

        daily = pd.DataFrame(daily_records)
        return BacktestResult(
            fills=fills,
            daily=daily,
            initial_capital=self.initial_capital,
            final_equity=float(daily["equity"].iloc[-1]),
        )

    # ---- 日内路径模拟 ----

    @staticmethod
    def _traverse(
        prev_close: float, bar: pd.Series, levels: list[GridLevel]
    ) -> list[tuple[GridLevel, OrderSide]]:
        """按关键点路径遍历日内，找到被触及的网格档位并按触发顺序返回。

        路径: prev_close -> open -> high -> low -> close。
        """
        points = [
            prev_close,
            float(bar["open"]),
            float(bar["high"]),
            float(bar["low"]),
            float(bar["close"]),
        ]
        triggered: set[int] = set()
        ordered: list[tuple[GridLevel, OrderSide]] = []

        for i in range(1, len(points)):
            p0, p1 = points[i - 1], points[i]
            if p0 == p1:
                continue
            lo, hi = (p0, p1) if p0 < p1 else (p1, p0)
            in_seg = [lv for lv in levels if lo <= lv.price <= hi and id(lv) not in triggered]
            if not in_seg:
                continue
            # 上升段：低位先触发；下降段：高位先触发
            in_seg.sort(key=lambda lv: lv.price, reverse=(p1 < p0))
            for lv in in_seg:
                triggered.add(id(lv))
                side = OrderSide.BUY if lv.qty > 0 else (OrderSide.SELL if lv.qty < 0 else None)
                if side is None:
                    # qty==0 的档是 breakout 标记，引擎另行处理
                    continue
                ordered.append((lv, side))
        return ordered

    # ---- 成交与费用 ----

    def _execute(
        self,
        level: GridLevel,
        side: OrderSide,
        date: pd.Timestamp,
        state: PortfolioState,
        reason: str = "grid",
    ) -> Fill | None:
        slip = self.slippage_bps / 10_000.0
        if side == OrderSide.BUY:
            fill_price = level.price * (1 + slip)
            qty = level.qty
            if qty <= 0 or qty % self.lot != 0:
                return None
            gross = fill_price * qty
            fee = max(gross * self.commission_rate, self.min_commission)
            total_cost = gross + fee
            if total_cost > state.cash + 1e-6:
                # 资金不足：按可买金额降档
                affordable = (state.cash - self.min_commission) / (fill_price * (1 + self.commission_rate))
                qty = max(int(affordable // self.lot) * self.lot, 0)
                if qty <= 0:
                    return None
                gross = fill_price * qty
                fee = max(gross * self.commission_rate, self.min_commission)
                total_cost = gross + fee
            # 更新均价
            new_pos = state.position + qty
            state.avg_cost = (
                (state.avg_cost * state.position + fill_price * qty) / new_pos
                if new_pos > 0
                else 0.0
            )
            state.position = new_pos
            state.cash -= total_cost
        else:  # SELL
            fill_price = level.price * (1 - slip)
            qty = -level.qty  # 卖出股数 = |level.qty|
            if qty <= 0:
                return None
            qty = min(qty, state.position)
            if qty <= 0:
                return None
            gross = fill_price * qty
            fee = max(gross * self.commission_rate, self.min_commission) + gross * self.stamp_tax
            state.position -= qty
            if state.position == 0:
                state.avg_cost = 0.0
            state.cash += gross - fee
        return Fill(
            date=date,
            side=side,
            price=fill_price,
            qty=qty,
            fee=fee,
            slippage=abs(fill_price - level.price) * qty,
            cash_after=state.cash,
            position_after=state.position,
            reason=reason,
        )
