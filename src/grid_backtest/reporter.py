"""回测结果输出（控制台 + 可选图表）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from .engine import BacktestResult

console = Console()


def print_metrics(result: "BacktestResult", ts_code: str, strategy_name: str) -> None:
    metrics = result.summary()
    table = Table(title=f"回测结果 · {ts_code} · {strategy_name}", show_header=False)
    table.add_column("指标", style="bold cyan")
    table.add_column("值", justify="right")

    rows = [
        ("区间总收益", f"{metrics['total_return'] * 100:.2f}%"),
        ("年化收益", f"{metrics['annualized_return'] * 100:.2f}%"),
        ("最大回撤", f"{metrics['max_drawdown'] * 100:.2f}%"),
        ("夏普比率", f"{metrics['sharpe']:.2f}"),
        ("胜率", f"{metrics['win_rate'] * 100:.2f}%"),
        ("成交笔数", f"{metrics['n_trades']}"),
        ("单笔均盈亏", f"¥{metrics['avg_pnl_per_trade']:.2f}"),
        ("最终权益", f"¥{result.final_equity:,.2f}"),
        ("初始资金", f"¥{result.initial_capital:,.2f}"),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)


def print_fills(result: "BacktestResult", limit: int = 20) -> None:
    fills = result.fills
    if not fills:
        console.print("[yellow]无成交[/yellow]")
        return
    table = Table(title=f"成交明细（最多 {limit} 条）")
    for col in ("日期", "方向", "价格", "数量", "费用", "原因"):
        table.add_column(col, justify="right" if col not in ("日期", "方向", "原因") else "left")
    for f in fills[:limit]:
        table.add_row(
            str(f.date.date()),
            f.side.value,
            f"{f.price:.3f}",
            f"{f.qty}",
            f"{f.fee:.2f}",
            f.reason,
        )
    console.print(table)
    if len(fills) > limit:
        console.print(f"[dim]… 其余 {len(fills) - limit} 条省略[/dim]")


def plot_equity(result: "BacktestResult", ts_code: str, path: str | None = None) -> None:
    """绘制资金曲线 + 价格曲线。"""
    import matplotlib.pyplot as plt

    daily = result.daily
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(daily["date"], daily["equity"], color="tab:blue", label="组合权益")
    ax1.set_ylabel("权益 (¥)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["close"], color="tab:gray", alpha=0.5, label="收盘价")
    ax2.set_ylabel("价格", color="tab:gray")
    ax2.tick_params(axis="y", labelcolor="tab:gray")

    plt.title(f"{ts_code} 网格回测资金曲线")
    fig.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        console.print(f"[green]图表已保存：{path}[/green]")
    else:
        plt.show()
