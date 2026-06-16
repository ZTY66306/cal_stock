"""选股结果输出（Rich 表格 + CSV）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from rich.table import Table

from ..reporter import console

if TYPE_CHECKING:
    from .screener import ScreenResult


def _fmt_value(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and (v != v)):  # NaN
        return "-"
    if isinstance(v, float):
        if abs(v) >= 1e8 or (abs(v) < 1e-3 and v != 0):
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return str(v)


def print_screen(result: "ScreenResult", top: int = 20) -> None:
    """Rich 表格展示 top N 标的。"""
    if result.df.empty:
        console.print("[yellow]选股结果为空[/yellow]")
        return
    n = min(top, len(result.df))
    df_show = result.df.head(n)

    cols: list[str] = ["ts_code", "name"]
    if "industry" in df_show.columns:
        cols.append("industry")
    cols.append("score")
    if result.mode == "both":
        cols += ["score_factor", "score_strategy"]

    # 因子列（不带 strat_ 前缀）
    for c in df_show.columns:
        if c not in cols and not c.startswith("strat_") and c not in (
            "ts_code", "name", "industry", "market", "list_date", "score",
        ):
            cols.append(c)

    # 策略指标列
    for c in sorted(df_show.columns):
        if c.startswith("strat_") and c not in cols:
            cols.append(c)

    table = Table(title=f"选股 · mode={result.mode} · universe={result.n_universe} · scored={result.n_screened}")
    for c in cols:
        align = "right" if c not in ("ts_code", "name", "industry") else "left"
        table.add_column(c, justify=align)

    for _, row in df_show.iterrows():
        line = [_fmt_value(row.get(c)) for c in cols]
        table.add_row(*line)
    console.print(table)


def export_csv(result: "ScreenResult", path: str) -> None:
    """导出全量结果到 CSV。"""
    result.df.to_csv(path, index=False)
    console.print(f"[green]已导出 {len(result.df)} 行到 {path}[/green]")


__all__ = ["print_screen", "export_csv"]