"""Universe 过滤的单元测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from grid_backtest.screen import Universe


def _make_universe() -> Universe:
    df = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "600519.SH", "300750.SZ", "688981.SH", "830799.BJ", "000666.SZ"],
            "name":    ["平安银行",  "贵州茅台", "宁德时代", "中芯国际", "某北交所", "*ST 华讯"],
            "industry":["银行",      "白酒",     "新能源",    "半导体",    "其他",     "通信"],
            "market":  ["主板",      "主板",     "创业板",    "科创板",    "北交所",    "主板"],
            "exchange":["SZSE",      "SSE",      "SZSE",     "SSE",      "BSE",     "SZSE"],
            "list_date": pd.to_datetime(
                ["1991-04-03", "2001-08-27", "2018-06-11", "2020-07-16", "2024-12-01", "1997-06-26"]
            ),
        }
    )
    return Universe(df=df)


# ---------- 构造 ----------

def test_universe_required_columns():
    bad = pd.DataFrame({"ts_code": ["x"]})  # 缺 name
    with pytest.raises(ValueError):
        Universe(df=bad)


def test_from_list():
    u = Universe.from_list(["000001.SZ", "600519.SH"])
    assert len(u) == 2
    assert u.symbols() == ["000001.SZ", "600519.SH"]


def test_from_list_dedup_keeps_order():
    u = Universe.from_list(["a", "b", "a", "c"])
    assert u.symbols() == ["a", "b", "c"]


# ---------- 过滤 ----------

def test_exclude_st_drops_st_names():
    u = _make_universe().exclude_st()
    codes = u.symbols()
    assert "000666.SZ" not in codes  # *ST 华讯
    assert len(u) == 5


def test_by_market():
    u = _make_universe().by_market(("创业板",))
    assert u.symbols() == ["300750.SZ"]


def test_by_market_multiple():
    u = _make_universe().by_market(("主板", "创业板"))
    codes = set(u.symbols())
    assert {"000001.SZ", "600519.SH", "300750.SZ", "000666.SZ"} <= codes


def test_by_exchange():
    u = _make_universe().by_exchange(("SSE",))
    codes = u.symbols()
    assert "600519.SH" in codes
    assert "000001.SZ" not in codes
    assert len(u) == 2


def test_by_industry():
    u = _make_universe().by_industry(("白酒",))
    assert u.symbols() == ["600519.SH"]


def test_min_list_days_drops_recent_ipos():
    u = _make_universe().min_list_days(180, pd.Timestamp("2024-12-31"))
    # 2024-12-01 上市的 830799.BJ 不满 180 天，被剔除
    codes = u.symbols()
    assert "830799.BJ" not in codes
    assert len(u) == 5


def test_chain_filters_compose():
    u = (_make_universe()
         .exclude_st()
         .by_market(("主板", "创业板"))
         .min_list_days(180, pd.Timestamp("2024-12-31")))
    # 000001 / 600519 / 300750 留
    codes = set(u.symbols())
    assert codes == {"000001.SZ", "600519.SH", "300750.SZ"}


def test_filter_empty_universe():
    empty = Universe(df=pd.DataFrame({"ts_code": [], "name": []}))
    assert empty.exclude_st().df.empty
    assert empty.by_market(("主板",)).df.empty


# ---------- symbols ----------

def test_symbols_preserves_df_order():
    u = _make_universe()
    assert u.symbols() == u.df["ts_code"].tolist()


def test_len():
    u = _make_universe()
    assert len(u) == 6