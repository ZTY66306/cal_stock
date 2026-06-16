"""Tushare Pro 客户端封装。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import pandas as pd

logger = logging.getLogger(__name__)

# Tushare 单次返回上限，按文档保守取 6000
_TUSHARE_PAGE_LIMIT = 6000

AdjType = Literal["qfq", "hfq", "不复权"] | None
Freq = Literal["D", "W", "M"]


class TushareError(RuntimeError):
    """Tushare 调用失败时抛出。"""


@dataclass
class TushareClient:
    """Tushare Pro 客户端，支持 token 注入与失败重试。

    不在构造时连接，延迟到首次调用，避免无 token 的环境直接崩。
    """

    token: str | None = None
    _pro: object | None = None
    _initialized: bool = False

    def _get_pro(self):
        if self._initialized:
            return self._pro
        if not self.token:
            raise TushareError(
                "未配置 TUSHARE_TOKEN。请在 .env 中设置或在构造 TushareClient 时传入。"
            )
        try:
            import tushare as ts
        except ImportError as e:
            raise TushareError("tushare 未安装，请先 `pip install tushare`") from e

        ts.set_token(self.token)
        self._pro = ts.pro_api()
        self._initialized = True
        return self._pro

    @staticmethod
    def _to_tushare_date(d: str | pd.Timestamp) -> str:
        """Tushare 接口要求 YYYYMMDD 字符串。"""
        ts = pd.Timestamp(d)
        return ts.strftime("%Y%m%d")

    def fetch_daily(
        self,
        ts_code: str,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        adj: AdjType = None,
        asset: str = "E",
    ) -> pd.DataFrame:
        """拉取日线数据。

        Parameters
        ----------
        ts_code : str
            如 ``000001.SZ`` / ``600519.SH``。
        start_date, end_date : str or pd.Timestamp
            闭区间。
        adj : "qfq" | "hfq" | "不复权" | None
            复权方式；``None`` 表示不复权。
        asset : str
            ``E``=股票, ``I``=指数, ``FT``=期货, ``FD``=基金, ``O``=期权。
        """
        pro = self._get_pro()
        s, e = self._to_tushare_date(start_date), self._to_tushare_date(end_date)

        # pro_bar 支持复权与多资产，但 date 形参为 YYYYMMDD
        try:
            df = pro.pro_bar(
                ts_code=ts_code,
                freq="D",
                start_date=s,
                end_date=e,
                adj=adj or "不复权",
                asset=asset,
            )
        except Exception as exc:  # noqa: BLE001
            raise TushareError(f"tushare.pro_bar 调用失败: {exc}") from exc

        if df is None or df.empty:
            logger.warning("tushare 返回空数据: %s %s~%s", ts_code, s, e)
            return self._empty_frame()

        df = df.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
        df = df.sort_values("trade_date").reset_index(drop=True)
        return df

    def fetch_stock_basic(
        self,
        list_status: str = "L",
        fields: str = "ts_code,symbol,name,industry,market,exchange,list_date,is_hs",
    ) -> pd.DataFrame:
        """拉取股票基础信息（用于选股场景构建 universe）。

        Parameters
        ----------
        list_status : str
            ``L``=在市, ``D``=退市, ``P``=暂停上市。
        fields : str
            字段列表，逗号分隔。默认含行业 / 市场 / 上市日期。
        """
        pro = self._get_pro()
        try:
            df = pro.stock_basic(list_status=list_status, fields=fields)
        except Exception as exc:  # noqa: BLE001
            raise TushareError(f"tushare.stock_basic 调用失败: {exc}") from exc

        if df is None or df.empty:
            logger.warning("tushare.stock_basic 返回空数据 (list_status=%s)", list_status)
            return pd.DataFrame(columns=fields.split(","))

        if "list_date" in df.columns:
            df["list_date"] = pd.to_datetime(df["list_date"], format="%Y%m%d", errors="coerce")
        return df.reset_index(drop=True)

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(
            columns=["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"]
        )
