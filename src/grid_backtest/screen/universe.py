"""股票池定义 + 链式过滤。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from ..data import TushareClient


_REQUIRED_COLS = ("ts_code", "name")


@dataclass
class Universe:
    """股票池。

    Attributes
    ----------
    df : pd.DataFrame
        含 ts_code / name / industry / market / exchange / list_date 等列。
    """

    df: pd.DataFrame

    def __post_init__(self) -> None:
        if self.df.empty:
            return
        missing = [c for c in _REQUIRED_COLS if c not in self.df.columns]
        if missing:
            raise ValueError(f"Universe 缺少必需列: {missing}")

    # ---------- 构造 ----------

    @classmethod
    def from_tushare(cls, client: TushareClient, list_status: str = "L") -> "Universe":
        df = client.fetch_stock_basic(list_status=list_status)
        return cls(df=df)

    @classmethod
    def from_list(cls, ts_codes: Iterable[str]) -> "Universe":
        """给一个 ts_code 列表构造 Universe（仅含 ts_code 列，其它列 NaN）。"""
        codes = list(dict.fromkeys(ts_codes))  # 去重保序
        df = pd.DataFrame({"ts_code": codes, "name": codes})
        return cls(df=df)

    # ---------- 过滤（链式，返回新 Universe）----------

    def exclude_st(self) -> "Universe":
        """剔除名字含 ``ST`` / ``*ST`` 的标的（含大小写）。"""
        if self.df.empty or "name" not in self.df.columns:
            return self
        name = self.df["name"].astype(str).str.upper()
        mask = ~name.str.contains("ST", regex=False)
        return Universe(df=self.df.loc[mask].reset_index(drop=True))

    def by_market(self, markets: Iterable[str]) -> "Universe":
        """按 ``market`` 字段过滤（如 ``("主板", "创业板")``）。

        注意：``market=主板`` 不区分沪 / 深；要精细切分用 ``by_exchange``。
        """
        if self.df.empty or "market" not in self.df.columns:
            return self
        mask = self.df["market"].isin(list(markets))
        return Universe(df=self.df.loc[mask].reset_index(drop=True))

    def by_exchange(self, exchanges: Iterable[str]) -> "Universe":
        """按 ``exchange`` 字段过滤（``SSE`` / ``SZSE`` / ``BSE``）。"""
        if self.df.empty or "exchange" not in self.df.columns:
            return self
        mask = self.df["exchange"].isin(list(exchanges))
        return Universe(df=self.df.loc[mask].reset_index(drop=True))

    def by_industry(self, industries: Iterable[str]) -> "Universe":
        """按行业字段过滤。空 industry 的标的会被一并剔除。"""
        if self.df.empty or "industry" not in self.df.columns:
            return self
        mask = self.df["industry"].isin(list(industries))
        return Universe(df=self.df.loc[mask].reset_index(drop=True))

    def min_list_days(self, days: int, ref_date: pd.Timestamp) -> "Universe":
        """剔除上市未满 ``days`` 天的标的（含 NaT）。"""
        if self.df.empty or "list_date" not in self.df.columns:
            return self
        ref = pd.Timestamp(ref_date)
        cutoff = ref - pd.Timedelta(days=days)
        mask = (self.df["list_date"].notna()) & (self.df["list_date"] <= cutoff)
        return Universe(df=self.df.loc[mask].reset_index(drop=True))

    # ---------- 访问 ----------

    def symbols(self) -> list[str]:
        return self.df["ts_code"].tolist()

    def __len__(self) -> int:
        return len(self.df)


__all__ = ["Universe"]