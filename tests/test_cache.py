"""ParquetCache 行为测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from grid_backtest.data import ParquetCache


def test_load_or_fetch_full_miss(tmp_cache_dir, fake_ohlcv):
    client = type("F", (), {})()  # 不会用到：提供 full 区间
    # 直接注入一个 fake client
    from tests.conftest import FakeTushareClient

    client = FakeTushareClient({("000001.SZ", "2024-01-01", "2024-03-29"): fake_ohlcv})
    cache = ParquetCache(cache_dir=tmp_cache_dir, client=client)

    df = cache.load_or_fetch("000001.SZ", "2024-01-01", "2024-03-29")
    assert len(df) == len(fake_ohlcv)
    assert (tmp_cache_dir / "D" / "000001.SZ.parquet").exists()
    meta = cache.list_cached()
    assert meta.loc[meta["ts_code"] == "000001.SZ", "rows"].iloc[0] == len(fake_ohlcv)


def test_load_or_fetch_incremental(tmp_cache_dir, fake_ohlcv):
    from tests.conftest import FakeTushareClient

    # 全量注入到 fake，cache 内部做增量请求
    client = FakeTushareClient({"000001.SZ": fake_ohlcv})
    cache = ParquetCache(cache_dir=tmp_cache_dir, client=client)
    cache.load_or_fetch("000001.SZ", "2024-01-01", "2024-02-13")
    # 第二次请求更长区间 → 应触发增量
    full = cache.load_or_fetch("000001.SZ", "2024-01-01", "2024-03-29")
    assert len(full) == len(fake_ohlcv)


def test_load_or_fetch_left_extension(tmp_cache_dir, fake_ohlcv):
    from tests.conftest import FakeTushareClient

    client = FakeTushareClient({"000001.SZ": fake_ohlcv})
    cache = ParquetCache(cache_dir=tmp_cache_dir, client=client)
    # 先缓存中间一段
    cache.load_or_fetch(
        "000001.SZ",
        str(fake_ohlcv.iloc[20]["trade_date"].date()),
        str(fake_ohlcv.iloc[39]["trade_date"].date()),
    )
    # 再请求一个向前延伸到首日的区间
    extended = cache.load_or_fetch("000001.SZ", "2024-01-01", "2024-03-29")
    assert extended["trade_date"].min() == fake_ohlcv["trade_date"].min()
    assert extended["trade_date"].max() == fake_ohlcv["trade_date"].max()


def test_load_only_local(tmp_cache_dir, fake_ohlcv):
    from tests.conftest import FakeTushareClient

    client = FakeTushareClient({("000001.SZ", "2024-01-01", "2024-03-29"): fake_ohlcv})
    cache = ParquetCache(cache_dir=tmp_cache_dir, client=client)
    cache.load_or_fetch("000001.SZ", "2024-01-01", "2024-03-29")
    df = cache.load("000001.SZ")
    assert len(df) == len(fake_ohlcv)


def test_load_missing_raises(tmp_cache_dir):
    cache = ParquetCache(cache_dir=tmp_cache_dir)
    with pytest.raises(FileNotFoundError):
        cache.load("600519.SH")
