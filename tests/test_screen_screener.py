"""Screener 主控的端到端测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from conftest import FakeTushareClient
from grid_backtest.data import ParquetCache
from grid_backtest.screen import Screener, Universe
from grid_backtest.strategy import EqualRatioGrid


# ---------- 工具：3 只合成行情 ----------

def _3_stocks(seed: int = 7) -> dict[str, pd.DataFrame]:
    """3 只股票：分别单调上涨 / 震荡 / 单调下跌，便于排序可观察。"""
    rng = np.random.default_rng(seed)
    frames: dict[str, pd.DataFrame] = {}
    for code, path in [
        ("000001.SZ", "up"),       # 强动量
        ("600519.SH", "osc"),      # 中性
        ("300750.SZ", "down"),     # 弱动量
    ]:
        n = 80
        dates = pd.bdate_range("2024-01-01", periods=n)
        if path == "up":
            closes = [10 + 0.1 * i for i in range(n)]
        elif path == "down":
            closes = [10 - 0.1 * i for i in range(n)]
        else:
            closes = 10 + 2 * np.sin(np.linspace(0, 6 * np.pi, n)) + rng.normal(0, 0.05, n)
        frames[code] = pd.DataFrame({
            "ts_code": code,
            "trade_date": dates,
            "open": closes, "high": [c + 0.15 for c in closes], "low": [c - 0.15 for c in closes],
            "close": closes,
            "vol": 1_000_000, "amount": 2e8,
        })
    return frames


# ---------- factor 模式 ----------

def test_factor_mode_returns_sorted_scores(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe(df=pd.DataFrame({"ts_code": list(_3_stocks().keys()),
                                  "name": ["PingAn", "Moutai", "CATL"],
                                  "industry": ["银行", "白酒", "新能源"]}))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="factor", n_jobs=1,
    ).run()
    assert not res.df.empty
    assert len(res.df) == 3
    assert "score" in res.df.columns
    assert "momentum_20d" in res.df.columns
    # 单调上涨的 000001.SZ 应排第一
    top = res.df.iloc[0]
    assert top["ts_code"] == "000001.SZ"
    assert top["momentum_20d"] > 0


def test_factor_mode_includes_universe_metadata(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe(df=pd.DataFrame({"ts_code": ["000001.SZ", "600519.SH", "300750.SZ"],
                                  "name": ["PingAn", "Moutai", "CATL"],
                                  "industry": ["银行", "白酒", "新能源"]}))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="factor",
    ).run()
    assert {"ts_code", "name", "industry", "score"} <= set(res.df.columns)


def test_factor_mode_filters_low_liquidity(tmp_path: Path):
    """把其中一只的 amount 调到很低，应被 min_avg_amount 过滤掉。"""
    frames = _3_stocks()
    frames["300750.SZ"]["amount"] = 1000.0  # 远低于默认 min
    fake = FakeTushareClient(frames)
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(frames.keys()))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="factor", min_avg_amount=1e7,
    ).run()
    codes = set(res.df["ts_code"])
    assert "300750.SZ" not in codes


# ---------- strategy 模式 ----------

def test_strategy_mode_runs_equal_ratio_and_scores(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="strategy",
        strategy_cls=EqualRatioGrid,
        strategy_params={"ratio": 0.05, "num_grids": 5, "capital_per_grid": 5000},
        fixed_fields={"center_price": 10.0},
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        min_trades=2,
    ).run()
    assert not res.df.empty
    assert "score" in res.df.columns
    assert "strat_sharpe" in res.df.columns
    assert "strat_total_return" in res.df.columns


def test_strategy_mode_drops_low_trade_count(tmp_path: Path):
    """当所有股票都不达 min_trades 时，df 为空。"""
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="strategy",
        strategy_cls=EqualRatioGrid,
        strategy_params={"ratio": 0.05, "num_grids": 5, "capital_per_grid": 5000},
        fixed_fields={"center_price": 10.0},
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        min_trades=10_000,  # 不可能达到
    ).run()
    assert res.df.empty


# ---------- both 模式 ----------

def test_both_mode_emits_two_score_columns(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="both",
        strategy_cls=EqualRatioGrid,
        strategy_params={"ratio": 0.05, "num_grids": 5, "capital_per_grid": 5000},
        fixed_fields={"center_price": 10.0},
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        min_trades=2,
    ).run()
    assert {"score", "score_factor", "score_strategy"} <= set(res.df.columns)


# ---------- 并行 ----------

def test_parallel_matches_serial(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache_s = ParquetCache(cache_dir=tmp_path / "s", client=fake)
    cache_p = ParquetCache(cache_dir=tmp_path / "p", client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    common = dict(
        universe=u,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="factor",
    )
    res_s = Screener(cache=cache_s, n_jobs=1, **common).run()
    res_p = Screener(cache=cache_p, n_jobs=2, **common).run()
    # 排序后 ts_code 顺序应一致（同一指标空间打分确定）
    assert res_s.df["ts_code"].tolist() == res_p.df["ts_code"].tolist()


# ---------- 空结果 ----------

def test_empty_universe_returns_empty_screen(tmp_path: Path):
    fake = FakeTushareClient({})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list([])
    res = Screener(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        mode="factor",
    ).run()
    assert res.df.empty
    assert res.n_screened == 0


# ---------- 校验 ----------

def test_invalid_mode_raises(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    with pytest.raises(ValueError):
        Screener(
            universe=u, cache=cache,
            start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
            mode="bogus",
        )


def test_strategy_mode_requires_strategy_cls(tmp_path: Path):
    fake = FakeTushareClient(_3_stocks())
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(list(_3_stocks().keys()))
    with pytest.raises(AssertionError):
        Screener(
            universe=u, cache=cache,
            start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
            mode="strategy",
            # 故意不传 strategy_cls
        ).run()