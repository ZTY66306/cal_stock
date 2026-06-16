"""共享 fixture：mock Tushare 客户端 + 合成行情。"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pytest

# 让 `src` 可被 import，无需安装
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grid_backtest.data import TushareClient  # noqa: E402


class FakeTushareClient(TushareClient):
    """不联网的假客户端：按 ts_code 路由到对应 DataFrame，按请求区间裁剪。

    支持两种 frames 形态：
        * {ts_code: DataFrame}  ——  全量缓存，调用时按日期裁剪
        * {(ts_code, start, end): DataFrame}  ——  精确匹配（保留以兼容老测试）
    """

    def __init__(self, frames: dict) -> None:
        super().__init__(token="fake")
        self.frames = frames
        self._initialized = True
        # 直接覆盖 _pro 以避免触发 ts.set_token
        self._pro = object()

    def fetch_daily(  # type: ignore[override]
        self,
        ts_code: str,
        start_date,
        end_date,
        adj=None,
        asset: str = "E",
    ) -> pd.DataFrame:
        # 优先精确匹配
        key = (ts_code, str(start_date)[:10], str(end_date)[:10])
        if key in self.frames:
            df = self.frames[key].copy()
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df.sort_values("trade_date").reset_index(drop=True)
        # 否则按 ts_code 全量裁剪
        if ts_code in self.frames:
            df = self.frames[ts_code].copy()
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            s = pd.Timestamp(start_date)
            e = pd.Timestamp(end_date)
            mask = (df["trade_date"] >= s) & (df["trade_date"] <= e)
            return df.loc[mask].sort_values("trade_date").reset_index(drop=True)
        return TushareClient._empty_frame()


@pytest.fixture
def fake_ohlcv() -> pd.DataFrame:
    """生成 60 个交易日的 sin 波动行情。"""
    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(42)
    close = 10 + np.sin(np.linspace(0, 6 * np.pi, 60)) * 1.5 + rng.normal(0, 0.1, 60)
    open_ = close + rng.normal(0, 0.05, 60)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.1, 0.03, 60))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.1, 0.03, 60))
    df = pd.DataFrame(
        {
            "ts_code": "000001.SZ",
            "trade_date": dates,
            "open": open_.round(2),
            "high": high.round(2),
            "low": low.round(2),
            "close": close.round(2),
            "vol": rng.integers(1_000_000, 5_000_000, 60),
            "amount": rng.integers(1e8, 5e8, 60),
        }
    )
    return df


@pytest.fixture
def tmp_cache_dir(tmp_path: Path) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    return d
