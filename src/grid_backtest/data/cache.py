"""Parquet 缓存层。

约定：
    {cache_dir}/{freq}/{ts_code}.parquet
    {cache_dir}/{freq}/_meta.parquet   # 各标的的 (min_date, max_date, rows) 索引

特点：
    * 增量更新：缓存存在时只拉取 last_date 之后的增量
    * 区间补齐：若 start_date 早于缓存的 min_date，自动重拉并合并去重
    * 元数据用于秒级判断"是否需要联网"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from .tushare_client import AdjType, TushareClient, TushareError

logger = logging.getLogger(__name__)

Freq = Literal["D", "W", "M"]


@dataclass
class ParquetCache:
    """基于本地 Parquet 的历史行情缓存。

    Parameters
    ----------
    cache_dir : Path
        缓存根目录。
    client : TushareClient | None
        缺省时按需从环境变量构造。允许测试时注入 mock 客户端。
    """

    cache_dir: Path
    client: TushareClient | None = None

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)

    # ---------- 路径 ----------

    def _freq_dir(self, freq: Freq) -> Path:
        d = self.cache_dir / freq
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _data_path(self, ts_code: str, freq: Freq) -> Path:
        return self._freq_dir(freq) / f"{ts_code}.parquet"

    def _meta_path(self, freq: Freq) -> Path:
        return self._freq_dir(freq) / "_meta.parquet"

    # ---------- 元数据 ----------

    def _read_meta(self, freq: Freq) -> pd.DataFrame:
        p = self._meta_path(freq)
        if not p.exists():
            return pd.DataFrame(columns=["ts_code", "min_date", "max_date", "rows"])
        return pd.read_parquet(p)

    def _write_meta(self, freq: Freq, meta: pd.DataFrame) -> None:
        meta.to_parquet(self._meta_path(freq), index=False)

    def _update_meta(self, ts_code: str, freq: Freq, df: pd.DataFrame) -> None:
        meta = self._read_meta(freq)
        rec = pd.DataFrame(
            [
                {
                    "ts_code": ts_code,
                    "min_date": df["trade_date"].min(),
                    "max_date": df["trade_date"].max(),
                    "rows": len(df),
                }
            ]
        )
        meta = meta[meta["ts_code"] != ts_code]
        meta = pd.concat([meta, rec], ignore_index=True)
        self._write_meta(freq, meta)

    # ---------- 核心 API ----------

    def has(self, ts_code: str, freq: Freq = "D") -> bool:
        return self._data_path(ts_code, freq).exists()

    def list_cached(self, freq: Freq = "D") -> pd.DataFrame:
        """列出已缓存的标的及日期范围。"""
        return self._read_meta(freq)

    def load(self, ts_code: str, freq: Freq = "D") -> pd.DataFrame:
        """仅从本地读取（不联网）。"""
        p = self._data_path(ts_code, freq)
        if not p.exists():
            raise FileNotFoundError(f"未缓存 {ts_code} @ {freq}：{p}")
        df = pd.read_parquet(p).sort_values("trade_date").reset_index(drop=True)
        return df

    def load_or_fetch(
        self,
        ts_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        freq: Freq = "D",
        adj: AdjType = None,
        asset: str = "E",
    ) -> pd.DataFrame:
        """优先读缓存，缺失时联网补齐并落盘。

        增量策略：
            * 若缓存不存在：拉取 [start, end] 全量
            * 若缓存存在且 start_date >= cached_min：拉取 [cached_max + 1day, end] 增量
            * 若缓存存在但 start_date < cached_min：拉取 [start, cached_min - 1day] 补前段
            * 若两个方向都要补：拉取 [start, end] 全量
        """
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        if start > end:
            raise ValueError(f"start_date ({start}) > end_date ({end})")

        cached = self._read_cache_if_any(ts_code, freq)
        if cached is None:
            return self._fetch_and_save(ts_code, start, end, freq, adj, asset)

        cmin, cmax = cached["trade_date"].min(), cached["trade_date"].max()
        need_left = start < cmin
        need_right = end > cmax

        if not need_left and not need_right:
            # 缓存已覆盖请求区间，按需裁剪
            mask = (cached["trade_date"] >= start) & (cached["trade_date"] <= end)
            return cached.loc[mask].reset_index(drop=True)

        if need_left and need_right:
            new_df = self._fetch(ts_code, start, end, freq, adj, asset)
            merged = self._merge(cached, new_df)
        elif need_left:
            new_df = self._fetch(ts_code, start, cmin - pd.Timedelta(days=1), freq, adj, asset)
            merged = self._merge(new_df, cached)
        else:  # need_right
            new_df = self._fetch(ts_code, cmax + pd.Timedelta(days=1), end, freq, adj, asset)
            merged = self._merge(cached, new_df)

        self._save(ts_code, freq, merged)
        self._update_meta(ts_code, freq, merged)
        mask = (merged["trade_date"] >= start) & (merged["trade_date"] <= end)
        return merged.loc[mask].reset_index(drop=True)

    def force_refresh(
        self,
        ts_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        freq: Freq = "D",
        adj: AdjType = None,
        asset: str = "E",
    ) -> pd.DataFrame:
        """忽略现有缓存，强制重新拉取。"""
        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        return self._fetch_and_save(ts_code, start, end, freq, adj, asset)

    # ---------- 内部工具 ----------

    def _read_cache_if_any(self, ts_code: str, freq: Freq) -> pd.DataFrame | None:
        p = self._data_path(ts_code, freq)
        if not p.exists():
            return None
        return pd.read_parquet(p).sort_values("trade_date").reset_index(drop=True)

    def _fetch_and_save(
        self,
        ts_code: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        freq: Freq,
        adj: AdjType,
        asset: str,
    ) -> pd.DataFrame:
        df = self._fetch(ts_code, start, end, freq, adj, asset)
        if df.empty:
            raise TushareError(f"未拉取到 {ts_code} {start.date()}~{end.date()} 的数据")
        self._save(ts_code, freq, df)
        self._update_meta(ts_code, freq, df)
        return df

    def _fetch(
        self,
        ts_code: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        freq: Freq,
        adj: AdjType,
        asset: str,
    ) -> pd.DataFrame:
        if self.client is None:
            from ..config import get_settings

            self.client = TushareClient(token=get_settings().tushare_token)
        return self.client.fetch_daily(
            ts_code=ts_code, start_date=start, end_date=end, adj=adj, asset=asset
        )

    def _save(self, ts_code: str, freq: Freq, df: pd.DataFrame) -> None:
        df.to_parquet(self._data_path(ts_code, freq), index=False)

    @staticmethod
    def _merge(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        """按 trade_date 去重合并，保留 left 优先。"""
        if left is None or left.empty:
            return right.reset_index(drop=True)
        if right is None or right.empty:
            return left.reset_index(drop=True)
        cols = [c for c in left.columns if c in right.columns]
        merged = pd.concat([left, right], ignore_index=True)
        merged = merged.drop_duplicates(subset=["trade_date"], keep="last")
        return merged.sort_values("trade_date").reset_index(drop=True)[
            ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"]
        ]
